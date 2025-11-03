use axum::{
    extract::State,
    http::StatusCode,
    response::IntoResponse,
    routing::{get, post},
    Json, Router,
};
use candle_core::{DType, Device, Tensor, D};
use candle_nn::{Linear, Module, VarBuilder, VarMap};
use common::*;
use std::collections::HashMap;
use std::sync::Arc;
use tokio::sync::RwLock;
use tracing::{info, warn};

const IMAGE_DIM: usize = 784;
const LABELS: usize = 10;

/// Server state shared across all handlers
#[derive(Clone)]
struct ServerState {
    models: Arc<RwLock<HashMap<String, ModelState>>>,
    test_dataset: Arc<TestDataset>,
}

/// State for a specific model
struct ModelState {
    global_model: Option<ModelParams>,
    status: ModelStatus,
    clients: Vec<String>,
    current_round: usize,
    total_rounds: usize,
    client_updates: HashMap<String, ModelParams>,
}

/// Test dataset stored on server
struct TestDataset {
    test_images: Tensor,
    test_labels: Tensor,
}

impl ServerState {
    async fn new() -> anyhow::Result<Self> {
        info!("Loading MNIST test dataset...");
        let m = candle_datasets::vision::mnist::load()?;
        let dev = Device::Cpu;

        let test_images = m.test_images.to_device(&dev)?;
        let test_labels = m.test_labels.to_dtype(DType::U32)?.to_device(&dev)?;

        Ok(Self {
            models: Arc::new(RwLock::new(HashMap::new())),
            test_dataset: Arc::new(TestDataset {
                test_images,
                test_labels,
            }),
        })
    }
}

/// Initialize a new model with random weights
fn initialize_model(dev: &Device) -> anyhow::Result<ModelParams> {
    let varmap = VarMap::new();
    let vs = VarBuilder::from_varmap(&varmap, DType::F32, dev);

    // Initialize with Kaiming normal (same as template)
    let ws = vs.get_with_hints(
        (LABELS, IMAGE_DIM),
        "weight",
        candle_nn::init::DEFAULT_KAIMING_NORMAL,
    )?;
    let bs = vs.get_with_hints(LABELS, "bias", candle_nn::init::ZERO)?;

    let linear = Linear::new(ws, Some(bs));
    ModelParams::from_linear(&linear)
}

/// Register a client
async fn register_handler(
    State(state): State<ServerState>,
    Json(req): Json<RegisterRequest>,
) -> impl IntoResponse {
    info!("Client {} registering for model {}", req.client_id, req.model_name);

    let mut models = state.models.write().await;
    let model_state = models.entry(req.model_name.clone()).or_insert_with(|| {
        info!("Creating new model: {}", req.model_name);
        ModelState {
            global_model: None,
            status: ModelStatus::Initialized,
            clients: Vec::new(),
            current_round: 0,
            total_rounds: 0,
            client_updates: HashMap::new(),
        }
    });

    if !model_state.clients.contains(&req.client_id) {
        model_state.clients.push(req.client_id.clone());
        info!("Client {} registered. Total clients: {}", req.client_id, model_state.clients.len());
    }

    (
        StatusCode::OK,
        Json(RegisterResponse {
            success: true,
            message: format!("Client {} registered for model {}", req.client_id, req.model_name),
        }),
    )
}

/// Initialize a model
async fn init_handler(
    State(state): State<ServerState>,
    Json(req): Json<InitRequest>,
) -> impl IntoResponse {
    info!("Initializing model: {}", req.model_name);

    let dev = Device::Cpu;
    let model_params = match initialize_model(&dev) {
        Ok(params) => params,
        Err(e) => {
            warn!("Failed to initialize model: {}", e);
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(RegisterResponse {
                    success: false,
                    message: format!("Failed to initialize: {}", e),
                }),
            );
        }
    };

    let mut models = state.models.write().await;
    let model_state = models.entry(req.model_name.clone()).or_insert_with(|| {
        ModelState {
            global_model: None,
            status: ModelStatus::Initialized,
            clients: Vec::new(),
            current_round: 0,
            total_rounds: 0,
            client_updates: HashMap::new(),
        }
    });

    model_state.global_model = Some(model_params);
    model_state.status = ModelStatus::Ready;
    model_state.current_round = 0;

    info!("Model {} initialized", req.model_name);

    (
        StatusCode::OK,
        Json(RegisterResponse {
            success: true,
            message: format!("Model {} initialized", req.model_name),
        }),
    )
}

/// Get current model
async fn get_model_handler(
    State(state): State<ServerState>,
    Json(req): Json<GetModelRequest>,
) -> impl IntoResponse {
    let models = state.models.read().await;

    match models.get(&req.model_name) {
        Some(model_state) => {
            if let Some(ref params) = model_state.global_model {
                (
                    StatusCode::OK,
                    Json(GetModelResponse {
                        model_params: params.clone(),
                        status: model_state.status.clone(),
                        round: model_state.current_round,
                    }),
                )
            } else {
                (
                    StatusCode::NOT_FOUND,
                    Json(GetModelResponse {
                        model_params: ModelParams {
                            weights: vec![],
                            biases: vec![],
                            weight_shape: (0, 0),
                            bias_shape: 0,
                        },
                        status: ModelStatus::Initialized,
                        round: 0,
                    }),
                )
            }
        }
        None => (
            StatusCode::NOT_FOUND,
            Json(GetModelResponse {
                model_params: ModelParams {
                    weights: vec![],
                    biases: vec![],
                    weight_shape: (0, 0),
                    bias_shape: 0,
                },
                status: ModelStatus::Initialized,
                round: 0,
            }),
        ),
    }
}

/// Client submits trained model
async fn update_model_handler(
    State(state): State<ServerState>,
    Json(req): Json<UpdateModelRequest>,
) -> impl IntoResponse {
    info!("Received model update from client {} for round {}", req.client_id, req.round);

    let mut models = state.models.write().await;

    match models.get_mut(&req.model_name) {
        Some(model_state) => {
            // Check if this is the current round
            if req.round != model_state.current_round {
                warn!("Client {} submitted for wrong round. Expected {}, got {}",
                      req.client_id, model_state.current_round, req.round);
                return (
                    StatusCode::BAD_REQUEST,
                    Json(UpdateModelResponse {
                        success: false,
                        message: "Wrong round".to_string(),
                    }),
                );
            }

            // Store the client's update
            model_state.client_updates.insert(req.client_id.clone(), req.model_params);

            info!("Received {}/{} client updates for round {}",
                  model_state.client_updates.len(),
                  model_state.clients.len(),
                  model_state.current_round);

            // Check if all clients have submitted
            if model_state.client_updates.len() == model_state.clients.len() {
                info!("All clients submitted. Performing FedAvg aggregation...");

                // Perform FedAvg
                let client_models: Vec<ModelParams> = model_state.client_updates.values().cloned().collect();
                match average_models(client_models) {
                    Ok(averaged_model) => {
                        model_state.global_model = Some(averaged_model);
                        model_state.client_updates.clear();

                        // Move to next round or finish
                        model_state.current_round += 1;
                        if model_state.current_round >= model_state.total_rounds {
                            model_state.status = ModelStatus::Ready;
                            info!("Training complete after {} rounds", model_state.total_rounds);
                        } else {
                            info!("Round {} complete. Starting round {}",
                                  model_state.current_round - 1,
                                  model_state.current_round);
                        }
                    }
                    Err(e) => {
                        warn!("Failed to average models: {}", e);
                        return (
                            StatusCode::INTERNAL_SERVER_ERROR,
                            Json(UpdateModelResponse {
                                success: false,
                                message: format!("Aggregation failed: {}", e),
                            }),
                        );
                    }
                }
            }

            (
                StatusCode::OK,
                Json(UpdateModelResponse {
                    success: true,
                    message: "Update received".to_string(),
                }),
            )
        }
        None => (
            StatusCode::NOT_FOUND,
            Json(UpdateModelResponse {
                success: false,
                message: "Model not found".to_string(),
            }),
        ),
    }
}

/// Start training rounds
async fn train_handler(
    State(state): State<ServerState>,
    Json(req): Json<TrainRequest>,
) -> impl IntoResponse {
    info!("Starting {} training rounds for model {}", req.rounds, req.model_name);

    let mut models = state.models.write().await;

    match models.get_mut(&req.model_name) {
        Some(model_state) => {
            if model_state.clients.is_empty() {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(RegisterResponse {
                        success: false,
                        message: "No clients registered".to_string(),
                    }),
                );
            }

            if model_state.global_model.is_none() {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(RegisterResponse {
                        success: false,
                        message: "Model not initialized".to_string(),
                    }),
                );
            }

            model_state.status = ModelStatus::Training;
            model_state.current_round = 0;
            model_state.total_rounds = req.rounds;
            model_state.client_updates.clear();

            info!("Training started with {} clients", model_state.clients.len());

            (
                StatusCode::OK,
                Json(RegisterResponse {
                    success: true,
                    message: format!("Training started for {} rounds", req.rounds),
                }),
            )
        }
        None => (
            StatusCode::NOT_FOUND,
            Json(RegisterResponse {
                success: false,
                message: "Model not found".to_string(),
            }),
        ),
    }
}

/// Test model accuracy
async fn test_handler(
    State(state): State<ServerState>,
    Json(req): Json<TestRequest>,
) -> impl IntoResponse {
    info!("Testing model: {}", req.model_name);

    let models = state.models.read().await;

    match models.get(&req.model_name) {
        Some(model_state) => {
            if let Some(ref params) = model_state.global_model {
                let dev = Device::Cpu;

                match params.to_linear(&dev) {
                    Ok(model) => {
                        match test_model(&model, &state.test_dataset) {
                            Ok(accuracy) => {
                                info!("Model {} accuracy: {:.2}%", req.model_name, accuracy * 100.0);
                                (StatusCode::OK, Json(TestResponse { accuracy }))
                            }
                            Err(e) => {
                                warn!("Failed to test model: {}", e);
                                (StatusCode::INTERNAL_SERVER_ERROR, Json(TestResponse { accuracy: 0.0 }))
                            }
                        }
                    }
                    Err(e) => {
                        warn!("Failed to convert model: {}", e);
                        (StatusCode::INTERNAL_SERVER_ERROR, Json(TestResponse { accuracy: 0.0 }))
                    }
                }
            } else {
                (StatusCode::BAD_REQUEST, Json(TestResponse { accuracy: 0.0 }))
            }
        }
        None => (StatusCode::NOT_FOUND, Json(TestResponse { accuracy: 0.0 })),
    }
}

/// Test model on the test dataset
fn test_model(model: &Linear, dataset: &TestDataset) -> anyhow::Result<f32> {
    let test_logits = model.forward(&dataset.test_images)?;
    let sum_ok = test_logits
        .argmax(D::Minus1)?
        .eq(&dataset.test_labels)?
        .to_dtype(DType::F32)?
        .sum_all()?
        .to_scalar::<f32>()?;
    let test_accuracy = sum_ok / dataset.test_labels.dims1()? as f32;
    Ok(test_accuracy)
}

/// Health check endpoint
async fn health_handler() -> impl IntoResponse {
    (StatusCode::OK, "Server is running")
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    // Initialize logging
    tracing_subscriber::fmt::init();

    info!("Initializing Federated Learning Server...");

    // Initialize server state
    let state = ServerState::new().await?;

    // Build router
    let app = Router::new()
        .route("/health", get(health_handler))
        .route("/register", post(register_handler))
        .route("/init", post(init_handler))
        .route("/train", post(train_handler))
        .route("/get", post(get_model_handler))
        .route("/update", post(update_model_handler))
        .route("/test", post(test_handler))
        .with_state(state);

    // Start server
    let addr = "0.0.0.0:3000";
    info!("Server listening on {}", addr);
    let listener = tokio::net::TcpListener::bind(addr).await?;

    axum::serve(listener, app).await?;

    Ok(())
}
