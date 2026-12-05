use clap::Parser;
use rust_control_plane::config::ServingConfig;
use sha2::{Digest, Sha256};
use std::{collections::HashMap, net::SocketAddr, path::PathBuf, sync::Arc};

#[derive(Debug, Parser)]
pub struct Args {
    #[arg(long)]
    pub config: PathBuf,
    #[arg(long)]
    pub control_socket: PathBuf,
    #[arg(long, default_value = "127.0.0.1:8001")]
    pub bind: SocketAddr,
}

#[derive(Clone)]
pub struct WorkerEndpoint {
    pub origin: String,
    pub token: String,
    pub model: String,
}

#[derive(Clone)]
pub struct GatewayConfig {
    pub raw: Arc<ServingConfig>,
    pub digest: String,
    pub workers: Arc<HashMap<String, WorkerEndpoint>>,
    pub api_token: Option<String>,
}

pub fn load(args: &Args) -> Result<GatewayConfig, String> {
    if !args.bind.ip().is_loopback() || args.bind.port() == 0 {
        return Err("bind must be a numeric loopback address with an explicit port".into());
    }
    let bytes = std::fs::read(&args.config).map_err(|_| "serving configuration cannot be read")?;
    let text = std::str::from_utf8(&bytes).map_err(|_| "serving configuration is not UTF-8")?;
    let value = rust_control_plane::control_protocol::parse_strict_json(bytes.as_slice())
        .map_err(|_| "serving configuration is not strict JSON")?;
    if !value.is_object() {
        return Err("serving configuration must be an object".into());
    }
    let raw = ServingConfig::parse(text).map_err(|_| "serving configuration is invalid")?;
    let workers = validate_workers(&raw)?;
    let digest = hex::encode(Sha256::digest(bytes));
    let api_token = match std::env::var_os("INFERENCE_API_TOKEN") {
        None => None,
        Some(value) => {
            let token = value
                .into_string()
                .map_err(|_| "public API credential is not valid UTF-8")?;
            if !valid_bearer_token(&token) {
                return Err("public API credential is not a valid bearer token".into());
            }
            Some(token)
        }
    };
    Ok(GatewayConfig {
        raw: Arc::new(raw),
        digest,
        workers: Arc::new(workers),
        api_token,
    })
}

fn validate_workers(config: &ServingConfig) -> Result<HashMap<String, WorkerEndpoint>, String> {
    let mut workers = HashMap::new();
    for worker in &config.workers {
        if worker.host != "local" {
            return Err("Rust gateway requires local managed workers".into());
        }
        let url =
            reqwest::Url::parse(&worker.endpoint).map_err(|_| "worker endpoint is invalid")?;
        let ip = url
            .host_str()
            .and_then(|host| host.parse::<std::net::IpAddr>().ok())
            .ok_or("worker endpoint must use a numeric IP address")?;
        if url.scheme() != "http"
            || !ip.is_loopback()
            || url.port().is_none()
            || !matches!(url.path(), "" | "/")
            || url.query().is_some()
            || url.fragment().is_some()
            || !url.username().is_empty()
            || url.password().is_some()
        {
            return Err("worker endpoint must be a numeric HTTP loopback origin".into());
        }
        let token = std::env::var(&worker.service_token_env)
            .map_err(|_| "a configured worker credential is missing")?;
        if !valid_bearer_token(&token) {
            return Err("a configured worker credential is not a valid bearer token".into());
        }
        workers.insert(
            worker.id.clone(),
            WorkerEndpoint {
                origin: url.origin().ascii_serialization(),
                token,
                model: worker.model.clone(),
            },
        );
    }
    if workers.len() != config.workers.len() || workers.is_empty() {
        return Err("worker identities are not unique".into());
    }
    Ok(workers)
}

fn valid_bearer_token(value: &str) -> bool {
    !value.is_empty()
        && value
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || b"-._~+/=".contains(&byte))
}
