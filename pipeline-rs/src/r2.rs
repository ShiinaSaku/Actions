use chrono::Utc;
use hmac::{Hmac, Mac};
use reqwest::{Client, Url};
use sha2::{Digest, Sha256};
use std::time::Duration;

type HmacSha256 = Hmac<Sha256>;

const IMMUTABLE_CACHE_CONTROL: &str = "public, max-age=31536000, immutable";

#[derive(Clone)]
pub struct R2Client {
    client: Client,
    endpoint: String,
    bucket: String,
    access_key: String,
    secret_key: String,
}

impl R2Client {
    pub fn new(
        client: Client,
        endpoint: String,
        bucket: String,
        access_key: String,
        secret_key: String,
    ) -> Self {
        Self {
            client,
            endpoint: endpoint.trim().trim_end_matches('/').to_string(),
            bucket: bucket.trim().to_string(),
            access_key: access_key.trim().to_string(),
            secret_key: secret_key.trim().to_string(),
        }
    }

    pub fn is_configured(&self) -> bool {
        !self.endpoint.is_empty()
            && !self.bucket.is_empty()
            && !self.access_key.is_empty()
            && !self.secret_key.is_empty()
    }

    pub async fn put_object(
        &self,
        key: &str,
        content_type: &str,
        body: &[u8],
    ) -> Result<(), String> {
        let clean_key = key.trim_start_matches('/');
        let raw_url = format!("{}/{}/{}", self.endpoint, self.bucket, clean_key);
        let parsed = Url::parse(&raw_url).map_err(|e| format!("invalid R2 url: {e}"))?;
        let host = parsed
            .host_str()
            .ok_or_else(|| "missing R2 host".to_string())?
            .to_string();
        let canonical_uri = parsed.path().to_string();

        let payload_hash = hex::encode(Sha256::digest(body));

        for attempt in 0..3 {
            let now = Utc::now();
            let amz_date = now.format("%Y%m%dT%H%M%SZ").to_string();
            let date_stamp = now.format("%Y%m%d").to_string();

            let canonical_headers = format!(
                "cache-control:{}\ncontent-type:{}\nhost:{}\nx-amz-content-sha256:{}\nx-amz-date:{}\n",
                IMMUTABLE_CACHE_CONTROL, content_type, host, payload_hash, amz_date
            );
            let signed_headers =
                "cache-control;content-type;host;x-amz-content-sha256;x-amz-date";

            let canonical_request = format!(
                "PUT\n{}\n\n{}\n{}\n{}",
                canonical_uri, canonical_headers, signed_headers, payload_hash
            );
            let credential_scope = format!("{date_stamp}/auto/s3/aws4_request");
            let req_hash = hex::encode(Sha256::digest(canonical_request.as_bytes()));
            let string_to_sign = format!(
                "AWS4-HMAC-SHA256\n{amz_date}\n{credential_scope}\n{req_hash}"
            );

            let signature = sign_v4(
                &self.secret_key,
                &date_stamp,
                "auto",
                "s3",
                &string_to_sign,
            )?;
            let auth_header = format!(
                "AWS4-HMAC-SHA256 Credential={}/{}, SignedHeaders={}, Signature={}",
                self.access_key, credential_scope, signed_headers, signature
            );

            let res = self
                .client
                .put(raw_url.as_str())
                .header("Authorization", auth_header)
                .header("Cache-Control", IMMUTABLE_CACHE_CONTROL)
                .header("Content-Type", content_type)
                .header("x-amz-content-sha256", &payload_hash)
                .header("x-amz-date", &amz_date)
                .body(body.to_vec())
                .timeout(Duration::from_secs(30))
                .send()
                .await;

            match res {
                Ok(resp) if resp.status().is_success() => return Ok(()),
                Ok(resp) => {
                    let status = resp.status();
                    if attempt == 2 {
                        let txt = resp.text().await.unwrap_or_default();
                        return Err(format!("R2 PUT {clean_key} failed ({status}): {txt}"));
                    }
                }
                Err(err) => {
                    if attempt == 2 {
                        return Err(format!("R2 PUT {clean_key} error: {err}"));
                    }
                }
            }
            tokio::time::sleep(Duration::from_millis(250 * (attempt + 1))).await;
        }

        Err("R2 upload retries exhausted".to_string())
    }
}

fn hmac_sha256(key: &[u8], data: &[u8]) -> Result<Vec<u8>, String> {
    let mut mac = HmacSha256::new_from_slice(key).map_err(|e| e.to_string())?;
    mac.update(data);
    Ok(mac.finalize().into_bytes().to_vec())
}

fn sign_v4(
    secret: &str,
    date_stamp: &str,
    region: &str,
    service: &str,
    string_to_sign: &str,
) -> Result<String, String> {
    let k_date = hmac_sha256(format!("AWS4{secret}").as_bytes(), date_stamp.as_bytes())?;
    let k_region = hmac_sha256(&k_date, region.as_bytes())?;
    let k_service = hmac_sha256(&k_region, service.as_bytes())?;
    let k_signing = hmac_sha256(&k_service, b"aws4_request")?;
    let sig = hmac_sha256(&k_signing, string_to_sign.as_bytes())?;
    Ok(hex::encode(sig))
}
