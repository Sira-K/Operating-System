use anyhow::Result;
use candle_core::{Device, Tensor};
use candle_nn::Linear;
use serde::{Deserialize, Serialize};

/// Represents the serializable model parameters
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelParams {
    pub weights: Vec<f32>,
    pub biases: Vec<f32>,
    pub weight_shape: (usize, usize),
    pub bias_shape: usize,
}

/// Status of a model
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub enum ModelStatus {
    Initialized,
    Training,
    Ready,
}

/// Request to register a client
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RegisterRequest {
    pub client_id: String,
    pub model_name: String,
}

/// Response from registration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RegisterResponse {
    pub success: bool,
    pub message: String,
}

/// Request to initialize a model
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InitRequest {
    pub model_name: String,
}

/// Request to start training
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainRequest {
    pub model_name: String,
    pub rounds: usize,
}

/// Request to get model
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GetModelRequest {
    pub model_name: String,
}

/// Response with model parameters
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GetModelResponse {
    pub model_params: ModelParams,
    pub status: ModelStatus,
    pub round: usize,
}

/// Client submits trained model
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UpdateModelRequest {
    pub client_id: String,
    pub model_name: String,
    pub model_params: ModelParams,
    pub round: usize,
}

/// Response from model update
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UpdateModelResponse {
    pub success: bool,
    pub message: String,
}

/// Request to test model
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TestRequest {
    pub model_name: String,
}

/// Response with test accuracy
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TestResponse {
    pub accuracy: f32,
}

impl ModelParams {
    /// Convert a Candle Linear model to serializable format
    pub fn from_linear(linear: &Linear) -> Result<Self> {
        let weight_tensor = linear.weight();
        let bias_tensor = linear
            .bias()
            .ok_or_else(|| anyhow::anyhow!("No bias found"))?;

        // Convert to Vec<f32>
        let weights: Vec<f32> = weight_tensor.flatten_all()?.to_vec1()?;

        let biases: Vec<f32> = bias_tensor.flatten_all()?.to_vec1()?;

        let weight_shape = weight_tensor.shape().dims2()?;
        let bias_shape = bias_tensor.shape().dims1()?;

        Ok(ModelParams {
            weights,
            biases,
            weight_shape,
            bias_shape,
        })
    }

    /// Convert serializable format back to Candle Linear model
    pub fn to_linear(&self, device: &Device) -> Result<Linear> {
        // Reconstruct weight tensor
        let weight_tensor = Tensor::from_vec(self.weights.clone(), self.weight_shape, device)?;

        // Reconstruct bias tensor
        let bias_tensor = Tensor::from_vec(self.biases.clone(), self.bias_shape, device)?;

        Ok(Linear::new(weight_tensor, Some(bias_tensor)))
    }
}

/// Average multiple models using FedAvg
pub fn average_models(models: Vec<ModelParams>) -> Result<ModelParams> {
    if models.is_empty() {
        anyhow::bail!("No models to average");
    }

    let n = models.len() as f32;
    let first = &models[0];

    // Initialize with zeros
    let mut avg_weights = vec![0.0; first.weights.len()];
    let mut avg_biases = vec![0.0; first.biases.len()];

    // Sum all models
    for model in &models {
        if model.weights.len() != avg_weights.len() {
            anyhow::bail!("Model weight dimensions mismatch");
        }
        if model.biases.len() != avg_biases.len() {
            anyhow::bail!("Model bias dimensions mismatch");
        }

        for (i, &w) in model.weights.iter().enumerate() {
            avg_weights[i] += w;
        }
        for (i, &b) in model.biases.iter().enumerate() {
            avg_biases[i] += b;
        }
    }

    // Divide by number of models
    for w in &mut avg_weights {
        *w /= n;
    }
    for b in &mut avg_biases {
        *b /= n;
    }

    Ok(ModelParams {
        weights: avg_weights,
        biases: avg_biases,
        weight_shape: first.weight_shape,
        bias_shape: first.bias_shape,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_averaging() {
        let model1 = ModelParams {
            weights: vec![1.0, 2.0, 3.0],
            biases: vec![0.1, 0.2],
            weight_shape: (3, 1),
            bias_shape: 2,
        };

        let model2 = ModelParams {
            weights: vec![3.0, 4.0, 5.0],
            biases: vec![0.3, 0.4],
            weight_shape: (3, 1),
            bias_shape: 2,
        };

        let avg = average_models(vec![model1, model2]).unwrap();

        assert_eq!(avg.weights, vec![2.0, 3.0, 4.0]);
        assert_eq!(avg.biases, vec![0.2, 0.3]);
    }
}
