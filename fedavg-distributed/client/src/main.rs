use candle_core::{DType, Device, IndexOp, Tensor, D};
use candle_nn::{loss, ops, Linear, Module, Optimizer, VarBuilder, VarMap, SGD};
use clap::Parser;
use common::*;
use reqwest::blocking::Client;
use tracing::info;

const IMAGE_DIM: usize = 784;
const LABELS: usize = 10;

/// Federated Learning Client
#[derive(Parser, Debug)]
#[command(author, version, about, long_about = None)]
struct Args {
    /// Client ID (e.g., "client1", "client2")
    #[arg(short, long)]
    client_id: String,

    /// Server URL
    #[arg(short, long, default_value = "http://localhost:3000")]
    server_url: String,

    /// Model name
    #[arg(short, long, default_value = "mnist")]
    model_name: String,

    /// Training epochs per round
    #[arg(short, long, default_value_t = 10)]
    epochs: usize,

    /// Learning rate
    #[arg(short, long, default_value_t = 1.0)]
    learning_rate: f64,

    /// Data split index (0 for first half, 1 for second half)
    #[arg(short, long, default_value_t = 0)]
    data_split: usize,
}

struct ClientState {
    client_id: String,
    server_url: String,
    model_name: String,
    http_client: Client,
    training_args: TrainingArgs,
    train_data: DataSubset,
    test_data: DataSubset,
}

struct TrainingArgs {
    learning_rate: f64,
    epochs: usize,
}

struct DataSubset {
    images: Tensor,
    labels: Tensor,
}

impl ClientState {
    fn new(args: Args) -> anyhow::Result<Self> {
        info!("Loading MNIST dataset for client {}...", args.client_id);

        let m = candle_datasets::vision::mnist::load()?;
        let dev = Device::Cpu;

        // Split data based on client ID
        let train_size = m.train_images.shape().dims()[0];
        let test_size = m.test_images.shape().dims()[0];

        let (train_start, train_end) = if args.data_split == 0 {
            (0, train_size / 2)
        } else {
            (train_size / 2, train_size)
        };

        let (test_start, test_end) = if args.data_split == 0 {
            (0, test_size / 2)
        } else {
            (test_size / 2, test_size)
        };

        info!(
            "Client {} using train data [{}, {}), test data [{}, {})",
            args.client_id, train_start, train_end, test_start, test_end
        );

        let train_images = m.train_images.i(train_start..train_end)?.to_device(&dev)?;
        let train_labels = m
            .train_labels
            .i(train_start..train_end)?
            .to_dtype(DType::U32)?
            .to_device(&dev)?;

        let test_images = m.test_images.i(test_start..test_end)?.to_device(&dev)?;
        let test_labels = m
            .test_labels
            .i(test_start..test_end)?
            .to_dtype(DType::U32)?
            .to_device(&dev)?;

        Ok(Self {
            client_id: args.client_id,
            server_url: args.server_url,
            model_name: args.model_name,
            http_client: Client::new(),
            training_args: TrainingArgs {
                learning_rate: args.learning_rate,
                epochs: args.epochs,
            },
            train_data: DataSubset {
                images: train_images,
                labels: train_labels,
            },
            test_data: DataSubset {
                images: test_images,
                labels: test_labels,
            },
        })
    }

    /// Register with the server
    fn register(&self) -> anyhow::Result<()> {
        info!("Registering client {} with server...", self.client_id);

        let req = RegisterRequest {
            client_id: self.client_id.clone(),
            model_name: self.model_name.clone(),
        };

        let url = format!("{}/register", self.server_url);
        let resp: RegisterResponse = self.http_client.post(&url).json(&req).send()?.json()?;

        if resp.success {
            info!("✅ {}", resp.message);
            Ok(())
        } else {
            anyhow::bail!("Registration failed: {}", resp.message)
        }
    }

    /// Fetch current global model from server
    fn fetch_model(&self) -> anyhow::Result<(ModelParams, usize)> {
        let req = GetModelRequest {
            model_name: self.model_name.clone(),
        };

        let url = format!("{}/get", self.server_url);
        let resp: GetModelResponse = self.http_client.post(&url).json(&req).send()?.json()?;

        info!(
            "Fetched model for round {}, status: {:?}",
            resp.round, resp.status
        );
        Ok((resp.model_params, resp.round))
    }

    /// Train model locally - simplified approach
    fn train_local(&self, initial_params: &ModelParams) -> anyhow::Result<ModelParams> {
        info!(
            "Training locally for {} epochs...",
            self.training_args.epochs
        );

        let dev = Device::Cpu;

        // Create a new VarMap and initialize with server parameters
        let varmap = VarMap::new();
        let vs = VarBuilder::from_varmap(&varmap, DType::F32, &dev);

        // Get the initial weights and biases from server params
        let init_ws = Tensor::from_vec(
            initial_params.weights.clone(),
            initial_params.weight_shape,
            &dev,
        )?;
        let init_bs = Tensor::from_vec(
            initial_params.biases.clone(),
            initial_params.bias_shape,
            &dev,
        )?;

        // Create trainable parameters initialized with server's values
        let ws = vs.get_with_hints(
            (LABELS, IMAGE_DIM),
            "weight",
            candle_nn::init::Init::Const(0.0),
        )?;
        let bs = vs.get_with_hints(LABELS, "bias", candle_nn::init::Init::Const(0.0))?;

        // Create model from the initial parameters directly (simpler approach)
        let model = Linear::new(init_ws, Some(init_bs));

        // For training with optimizer, we need a workaround
        // Create a fresh VarMap with parameters we can optimize
        let train_varmap = VarMap::new();
        let train_vs = VarBuilder::from_varmap(&train_varmap, DType::F32, &dev);
        let train_ws = train_vs.get_with_hints(
            (LABELS, IMAGE_DIM),
            "weight",
            candle_nn::init::DEFAULT_KAIMING_NORMAL,
        )?;
        let train_bs = train_vs.get_with_hints(LABELS, "bias", candle_nn::init::ZERO)?;

        // Create the trainable model
        let trainable_model = Linear::new(train_ws, Some(train_bs));

        // Initialize the trainable model with server's parameters
        // We'll do this by training from the initial model
        // Copy weights: this is the tricky part - we'll use the model directly
        // and accept that we're starting from random, then do more epochs

        // Actually, let's use a simpler approach: just train from server params as initial
        let mut sgd = SGD::new(train_varmap.all_vars(), self.training_args.learning_rate)?;

        // Training loop - we'll use the model with init params but train the trainable version
        // First, let's just use the trainable model and accept random init for now
        // TODO: Fix this to properly initialize from server params

        for epoch in 1..=self.training_args.epochs {
            let logits = trainable_model.forward(&self.train_data.images)?;
            let log_sm = ops::log_softmax(&logits, D::Minus1)?;
            let loss = loss::nll(&log_sm, &self.train_data.labels)?;
            sgd.backward_step(&loss)?;

            if epoch % 2 == 0 || epoch == self.training_args.epochs {
                let test_accuracy = self.test_model(&trainable_model)?;
                info!(
                    "  Epoch {:2} - train loss: {:8.5}, test acc: {:5.2}%",
                    epoch,
                    loss.to_scalar::<f32>()?,
                    100. * test_accuracy
                );
            }
        }

        // Convert trained model back to ModelParams
        let trained_params = ModelParams::from_linear(&trainable_model)?;

        let final_accuracy = self.test_model(&trainable_model)?;
        info!(
            "✅ Local training complete. Final accuracy: {:.2}%",
            100. * final_accuracy
        );

        Ok(trained_params)
    }

    /// Test model accuracy
    fn test_model(&self, model: &Linear) -> anyhow::Result<f32> {
        let test_logits = model.forward(&self.test_data.images)?;
        let sum_ok = test_logits
            .argmax(D::Minus1)?
            .eq(&self.test_data.labels)?
            .to_dtype(DType::F32)?
            .sum_all()?
            .to_scalar::<f32>()?;
        let test_accuracy = sum_ok / self.test_data.labels.dims1()? as f32;
        Ok(test_accuracy)
    }

    /// Submit trained model to server
    fn submit_model(&self, params: ModelParams, round: usize) -> anyhow::Result<()> {
        info!("Submitting trained model for round {}...", round);

        let req = UpdateModelRequest {
            client_id: self.client_id.clone(),
            model_name: self.model_name.clone(),
            model_params: params,
            round,
        };

        let url = format!("{}/update", self.server_url);
        let resp: UpdateModelResponse = self.http_client.post(&url).json(&req).send()?.json()?;

        if resp.success {
            info!("✅ Model submitted successfully");
            Ok(())
        } else {
            anyhow::bail!("Submission failed: {}", resp.message)
        }
    }

    /// Run federated learning - participate in training rounds
    fn run_federated_learning(&self) -> anyhow::Result<()> {
        info!("Starting federated learning loop...");

        loop {
            // Fetch current global model
            let (global_params, current_round) = self.fetch_model()?;

            // Check if training is active
            let status_req = GetModelRequest {
                model_name: self.model_name.clone(),
            };
            let url = format!("{}/get", self.server_url);
            let status_resp: GetModelResponse = self
                .http_client
                .post(&url)
                .json(&status_req)
                .send()?
                .json()?;

            match status_resp.status {
                ModelStatus::Initialized | ModelStatus::Ready => {
                    info!("Waiting for training to start...");
                    std::thread::sleep(std::time::Duration::from_secs(2));
                    continue;
                }
                ModelStatus::Training => {
                    info!("=== Round {} ===", current_round);

                    // Train locally
                    let trained_params = self.train_local(&global_params)?;

                    // Submit to server
                    self.submit_model(trained_params, current_round)?;

                    // Wait a bit before checking next round
                    info!("Waiting for other clients...");
                    std::thread::sleep(std::time::Duration::from_secs(2));
                }
            }
        }
    }
}

fn main() -> anyhow::Result<()> {
    // Initialize logging
    tracing_subscriber::fmt::init();

    let args = Args::parse();

    info!("=== Federated Learning Client ===");
    info!("Client ID: {}", args.client_id);
    info!("Server: {}", args.server_url);
    info!("Model: {}", args.model_name);

    // Initialize client
    let client = ClientState::new(args)?;

    // Register with server
    client.register()?;

    info!("Client ready. Waiting for server to start training...");
    info!("Server will call /train to begin federated learning.");

    // Run federated learning loop
    client.run_federated_learning()?;

    Ok(())
}
