use crate::layers::cublaslt::get_cublas_lt_wrapper;
use candle::{Device, Result, Tensor};
use serde::Deserialize;

#[derive(Debug, Deserialize, PartialEq, Clone)]
#[serde(rename_all = "lowercase")]
pub enum HiddenAct {
    // NOTE: `GeluErf` is excluded due to incompatibility with cuBLASLt, as only GeLU + tanh
    // approximation is implemented due to efficiency, so GeLU is standardized to tanh approx. with
    // slight numerical deviation from GeLU erf (neglible on inference quality)
    #[serde(alias = "gelu_new", alias = "gelu_pytorch_tanh")]
    Gelu,
    Relu,
    Silu,
    Swiglu,
    Tanh,
}

impl HiddenAct {
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        match self {
            Self::Gelu => x.gelu(),
            Self::Relu => x.relu(),
            Self::Silu => x.silu(),
            Self::Swiglu => candle_nn::ops::swiglu(x),
            Self::Tanh => x.tanh(),
        }
    }
}

#[derive(Debug)]
pub struct Linear {
    weight: Tensor,
    bias: Option<Tensor>,
    act: Option<HiddenAct>,
    span: tracing::Span,
}

impl Linear {
    pub fn new(weight: Tensor, bias: Option<Tensor>, act: Option<HiddenAct>) -> Self {
        let span = tracing::span!(tracing::Level::TRACE, "linear");

        Self {
            weight,
            bias,
            act,
            span,
        }
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let _enter = self.span.enter();

        #[allow(unused)]
        if let (Device::Cuda(_), Some(cublaslt)) = (x.device(), get_cublas_lt_wrapper()) {
            match x.dims() {
                &[bsize, _, _] => cublaslt.batch_matmul(
                    &self.weight.broadcast_left(bsize)?,
                    x,
                    None,
                    None,
                    None,
                    self.bias.as_ref(),
                    self.act.clone(),
                ),
                _ => cublaslt.matmul(
                    &self.weight,
                    x,
                    None,
                    None,
                    None,
                    self.bias.as_ref(),
                    self.act.clone(),
                ),
            }
        } else {
            let (x, w) = match x.dims() {
                &[bsize, _, _] => (x, self.weight.broadcast_left(bsize)?.t()?),
                // Metal requires contiguous 2D inputs, and BLAS-backed CPU matmul rejects
                // row-strided left-hand inputs such as CLS-pooled embeddings.
                _ => (&x.contiguous()?, self.weight.t()?),
            };
            let x = x.matmul(&w)?;

            let x = match &self.bias {
                None => Ok(x),
                Some(bias) => x.broadcast_add(bias),
            }?;

            if let Some(act) = &self.act {
                match act {
                    HiddenAct::Gelu => x.gelu(),
                    HiddenAct::Relu => x.relu(),
                    HiddenAct::Silu => x.silu(),
                    HiddenAct::Swiglu => candle_nn::ops::swiglu(&x),
                    HiddenAct::Tanh => x.tanh(),
                }
            } else {
                Ok(x)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle::IndexOp;

    #[test]
    fn linear_accepts_strided_2d_cls_pooling_input() -> Result<()> {
        // Without `.contiguous()` in the 2D arm, a batched CLS view fails on CPU with
        // `accelerate` or `mkl`. The default CPU matmul accepts the strided layout and
        // passes either way.
        let device = &Device::Cpu;
        let t =
            Tensor::from_iter((1..=24).map(|value| value as f32), device)?.reshape((2, 3, 4))?;
        let x = t.i((.., 0))?;
        assert!(!x.is_contiguous());

        let weight = Tensor::new(
            &[
                [1.0f32, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
                [1.0, -1.0, 2.0, 1.0],
            ],
            device,
        )?;
        let bias = Tensor::new(&[1.0f32, 2.0, 3.0, 4.0, 5.0], device)?;
        let layer = Linear::new(weight, Some(bias), None);

        let actual = layer.forward(&x)?.to_vec2::<f32>()?;
        let expected = layer.forward(&x.contiguous()?)?.to_vec2::<f32>()?;
        assert_eq!(actual, expected);
        assert_eq!(actual[0], [2.0, 4.0, 6.0, 8.0, 14.0]);
        assert_eq!(actual[1], [14.0, 16.0, 18.0, 20.0, 50.0]);
        Ok(())
    }
}
