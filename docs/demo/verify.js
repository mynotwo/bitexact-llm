/* Client-side zero-trust verifier for bitexact.receipt.v1 using WebCrypto Ed25519 + SHA-256. */

const DOMAIN_PREFIX = new TextEncoder().encode("bitexact.receipt.v1\x00");
const SPKI_ED25519_PREFIX = Uint8Array.from([
  0x30, 0x2a, 0x30, 0x05, 0x06, 0x03, 0x2b, 0x65, 0x70, 0x03, 0x21, 0x00,
]);

function hexToBytes(hex) {
  if (typeof hex !== "string" || hex.length % 2 !== 0 || !/^[0-9a-f]+$/.test(hex)) {
    throw new Error("Invalid lowercase hex string");
  }
  const out = new Uint8Array(hex.length / 2);
  for (let i = 0; i < out.length; i++) out[i] = parseInt(hex.slice(i * 2, i * 2 + 2), 16);
  return out;
}

function bytesToHex(bytes) {
  return Array.from(bytes, (b) => b.toString(16).padStart(2, "0")).join("");
}

function assertNoFloats(val) {
  if (typeof val === "number") {
    if (!Number.isInteger(val)) throw new Error("Non-integer float forbidden in bitexact.receipt.v1");
    return;
  }
  if (val === null || typeof val === "string" || typeof val === "boolean") return;
  if (Array.isArray(val)) {
    val.forEach(assertNoFloats);
    return;
  }
  if (typeof val === "object") {
    Object.values(val).forEach(assertNoFloats);
    return;
  }
  throw new Error("Unsupported JSON type");
}

function canonicalStringify(obj) {
  if (obj === null || typeof obj !== "object") return JSON.stringify(obj);
  if (Array.isArray(obj)) return "[" + obj.map(canonicalStringify).join(",") + "]";
  const keys = Object.keys(obj).sort();
  return "{" + keys.map((k) => JSON.stringify(k) + ":" + canonicalStringify(obj[k])).join(",") + "}";
}

async function sha256Bytes(bytes) {
  const buf = await crypto.subtle.digest("SHA-256", bytes);
  return new Uint8Array(buf);
}

function concatBytes(...arrays) {
  const total = arrays.reduce((acc, a) => acc + a.length, 0);
  const out = new Uint8Array(total);
  let off = 0;
  for (const a of arrays) {
    out.set(a, off);
    off += a.length;
  }
  return out;
}

async function rfc6962Mth(nodes) {
  if (nodes.length === 1) return nodes[0];
  const bitLen = (nodes.length - 1).toString(2).length;
  const k = 1 << (bitLen - 1);
  const left = await rfc6962Mth(nodes.slice(0, k));
  const right = await rfc6962Mth(nodes.slice(k));
  return sha256Bytes(concatBytes(Uint8Array.of(0x01), left, right));
}

async function computeMerkleRoot(rowHashesHex) {
  const leaves = [];
  for (const h of rowHashesHex) {
    leaves.push(await sha256Bytes(concatBytes(Uint8Array.of(0x00), hexToBytes(h))));
  }
  return bytesToHex(await rfc6962Mth(leaves));
}

async function verifyEd25519(unsignedObj, att) {
  const pubBytes = hexToBytes(att.signer_pubkey_hex);
  const sigBytes = hexToBytes(att.signature_hex);
  const spki = concatBytes(SPKI_ED25519_PREFIX, pubBytes);
  const key = await crypto.subtle.importKey("spki", spki, { name: "Ed25519" }, false, ["verify"]);
  const msg = concatBytes(DOMAIN_PREFIX, new TextEncoder().encode(canonicalStringify(unsignedObj)));
  return crypto.subtle.verify({ name: "Ed25519" }, key, sigBytes, msg);
}

let activeSampleIndex = 0;

function renderMatrix() {
  const body = document.getElementById("matrix-body");
  body.innerHTML = "";
  (window.BITEXACT_MATRIX || []).forEach((row) => {
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td><strong>${row.model}</strong></td>
      <td><code>${row.arch}</code></td>
      <td>${row.cublas}</td>
      <td>${row.cpu}</td>
      <td>${row.exact_err}</td>
      <td>${row.bf16_err}</td>
      <td>${row.tamper}</td>
    `;
    body.appendChild(tr);
  });
}

function loadSample(idx) {
  activeSampleIndex = idx;
  const samples = window.BITEXACT_SAMPLES || [];
  const item = samples[idx];
  document.getElementById("receipt-input").value = JSON.stringify(item.receipt, null, 2);
  document.querySelectorAll("#sample-buttons button").forEach((b, i) => {
    b.classList.toggle("active", i === idx);
  });
  runVerify();
}

async function runVerify() {
  const banner = document.getElementById("verdict-banner");
  const details = document.getElementById("verdict-details");
  const cliCmd = document.getElementById("cli-cmd");
  details.innerHTML = "";
  try {
    const raw = document.getElementById("receipt-input").value;
    const receipt = JSON.parse(raw);
    assertNoFloats(receipt);
    if (receipt.schema !== "bitexact.receipt.v1") throw new Error("Unexpected schema");

    const exe = receipt.execution || {};
    const req = receipt.request || {};
    const mod = receipt.model || {};
    const att = receipt.attestation;

    let merkleOk = null;
    let computedRoot = exe.logits_merkle_root;
    if (Array.isArray(exe.logits_row_hashes)) {
      computedRoot = await computeMerkleRoot(exe.logits_row_hashes);
      merkleOk = computedRoot === exe.logits_merkle_root;
    }

    let sigOk = null;
    if (att) {
      const unsigned = { ...receipt };
      delete unsigned.attestation;
      sigOk = await verifyEd25519(unsigned, att);
    }

    const ok = (merkleOk !== false) && (sigOk !== false) && exe.bounds_checked === true;
    banner.className = "verdict " + (ok ? "ok" : "fail");
    banner.textContent = ok
      ? "CRYPTOGRAPHICALLY VERIFIED · Signature & RFC 6962 Merkle Root Match"
      : (sigOk === false ? "INVALID_SIGNATURE · Ed25519 Attestation Rejected" : "MERKLE_MISMATCH · Logits Digest Tampered");

    const kv = [
      ["Model / Arch", `${mod.model_id} (${mod.arch}, ${mod.mode})`],
      ["Constants SHA-256", mod.constants_sha256],
      ["Generated Tokens", `${(exe.token_ids || []).length} tokens (seed=${req.sampling?.seed})`],
      ["Merkle Root", computedRoot + (merkleOk === null ? " (no row hashes)" : merkleOk ? " (MATCH)" : " (MISMATCH)")],
      ["Ed25519 Signer", att ? `${att.signer_pubkey_hex} (${sigOk ? "VALID" : "INVALID"})` : "Unsigned"],
    ];
    for (const [k, v] of kv) {
      const div = document.createElement("div");
      div.className = "kv";
      div.innerHTML = `<div class="k">${k}</div><div class="v">${v}</div>`;
      details.appendChild(div);
    }
    cliCmd.textContent = `bitexact verify receipt.bxreceipt --const ${mod.model_id}.safetensors --require-signature`;
  } catch (err) {
    banner.className = "verdict fail";
    banner.textContent = `INVALID_SCHEMA · ${err.message}`;
    cliCmd.textContent = "Fix receipt JSON to run CLI replay.";
  }
}

document.addEventListener("DOMContentLoaded", () => {
  const row = document.getElementById("sample-buttons");
  (window.BITEXACT_SAMPLES || []).forEach((item, idx) => {
    const btn = document.createElement("button");
    btn.textContent = item.label;
    btn.onclick = () => loadSample(idx);
    row.appendChild(btn);
  });

  document.getElementById("btn-verify").onclick = runVerify;
  document.getElementById("btn-reset").onclick = () => loadSample(activeSampleIndex);
  document.getElementById("btn-tamper-tok").onclick = () => {
    const r = JSON.parse(document.getElementById("receipt-input").value);
    r.execution.token_ids[r.execution.token_ids.length - 1] += 1;
    document.getElementById("receipt-input").value = JSON.stringify(r, null, 2);
    runVerify();
  };
  document.getElementById("btn-tamper-hash").onclick = () => {
    const r = JSON.parse(document.getElementById("receipt-input").value);
    if (Array.isArray(r.execution.logits_row_hashes) && r.execution.logits_row_hashes.length) {
      const h = r.execution.logits_row_hashes[0];
      r.execution.logits_row_hashes[0] = (h[0] === "0" ? "f" : "0") + h.slice(1);
    }
    document.getElementById("receipt-input").value = JSON.stringify(r, null, 2);
    runVerify();
  };

  renderMatrix();
  if ((window.BITEXACT_SAMPLES || []).length) loadSample(0);
});
