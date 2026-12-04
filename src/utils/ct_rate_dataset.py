"""CT-RATE patch token dataset.

Supports two report sources:
  - CSV (preferred): Findings_EN column from train_reports.csv / validation_reports.csv
  - JSON (legacy):   per-organ JSON files from GPT-4o-mini pipeline

CT tokens: loaded from .npy files indexed by parquet, optionally preloaded to RAM.
"""

import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset


def _pool_tokens(arr: np.ndarray, n_ct_tokens: int) -> np.ndarray:
    """Adaptive average pool (N, D) → (n_ct_tokens, D)."""
    t = torch.from_numpy(arr).float().t().unsqueeze(0)
    pooled = F.adaptive_avg_pool1d(t, n_ct_tokens)
    return pooled.squeeze(0).t().numpy()


def _get_report_text_json(data: dict) -> str:
    """Legacy: extract text from GPT-4o-mini JSON format."""
    findings = []
    for organ, content in data.items():
        if organ == "general":
            continue
        if isinstance(content, dict):
            f = content.get("findings")
            if f and f not in ("not_examined", None):
                findings.append(f"{organ}: {f}")
    gen = data.get("general", "not_examined")
    if gen and gen not in ("not_examined", None):
        findings.append(f"General: {gen}")
    return " ".join(findings) if findings else "CT scan study."


class CTRateDataset(Dataset):
    """CT-RATE dataset returning (ct_latent, input_ids) pairs.

    Report text priority:
      1. CSV file (Findings_EN) if report_csv is provided and VolumeName matches
      2. JSON file (report_dir) as fallback
    """

    def __init__(
        self,
        parquet_path: str,
        tokenizer,
        n_ct_tokens: int = 512,
        report_max_len: int = 256,
        preload_to_ram: bool = False,
        # CSV source (preferred)
        report_csv: str = None,
        # JSON source (legacy fallback)
        report_dir: str = None,
    ):
        df = pd.read_parquet(parquet_path)
        self.n_ct_tokens = n_ct_tokens
        self.report_max_len = report_max_len
        self.tokenizer = tokenizer

        # Build report lookup: VolumeName → text
        self._report_cache = {}
        if report_csv and os.path.isfile(report_csv):
            csv_df = pd.read_csv(report_csv)
            for _, row in csv_df.iterrows():
                text = str(row.get("Findings_EN", "") or "").strip()
                if text and text.lower() not in ("nan", "not given", ""):
                    self._report_cache[row["VolumeName"]] = text
            print(f"[CTRateDataset] Loaded {len(self._report_cache)} reports from CSV: {report_csv}")

        # Build index: parquet rows with valid CT embeddings
        self.records = []   # (emb_path, volume_name, json_path_or_None)
        for _, row in df.iterrows():
            stem = row.VolumeName.replace(".nii.gz", "").replace(".nii", "")
            jf = os.path.join(report_dir, stem + ".json") if report_dir else None
            self.records.append((row.embedding_abs, row.VolumeName, jf))

        self._ct_cache = None
        if preload_to_ram:
            self._preload()

    def _preload(self):
        import threading
        n = len(self.records)
        D = 1024
        n_threads = 32
        print(f"[CTRateDataset] Preloading {n} CT arrays (~{n * self.n_ct_tokens * D * 2 / 1e9:.1f} GB float16)...")
        cache = np.empty((n, self.n_ct_tokens, D), dtype=np.float16)
        done = [0]
        lock = threading.Lock()

        def _load_range(start, end):
            for i in range(start, end):
                try:
                    tokens = np.load(self.records[i][0])
                    cache[i] = _pool_tokens(tokens, self.n_ct_tokens).astype(np.float16)
                except Exception:
                    cache[i] = np.zeros((self.n_ct_tokens, D), dtype=np.float16)
                with lock:
                    done[0] += 1
                    if done[0] % 1000 == 0:
                        print(f"  {done[0]}/{n} loaded", flush=True)

        chunk = (n + n_threads - 1) // n_threads
        threads = [threading.Thread(target=_load_range, args=(i * chunk, min((i + 1) * chunk, n)))
                   for i in range(n_threads)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self._ct_cache = cache
        print(f"[CTRateDataset] Preload complete. ~{cache.nbytes / 1e9:.1f} GB in RAM.", flush=True)

    def __len__(self):
        return len(self.records)

    def _get_text(self, volume_name: str, json_path) -> str:
        # 1. Try CSV cache
        if volume_name in self._report_cache:
            return self._report_cache[volume_name]
        # 2. Fallback to JSON
        if json_path:
            for attempt in range(3):
                try:
                    import json
                    with open(json_path) as f:
                        data = json.load(f)
                    return _get_report_text_json(data)
                except (FileNotFoundError, OSError):
                    if attempt < 2:
                        time.sleep(0.5)
        return "CT scan study."

    def __getitem__(self, idx: int) -> dict:
        emb_path, volume_name, jf = self.records[idx]

        if self._ct_cache is not None:
            ct_latent = self._ct_cache[idx].astype(np.float32)
        else:
            try:
                tokens = np.load(emb_path)
                ct_latent = _pool_tokens(tokens, self.n_ct_tokens).astype(np.float32)
            except Exception:
                return self.__getitem__((idx + 1) % len(self.records))

        text = self._get_text(volume_name, jf)
        if not text:
            return self.__getitem__((idx + 1) % len(self.records))

        input_ids = self.tokenizer(
            text,
            max_length=self.report_max_len,
            padding="max_length",
            truncation=True,
        ).input_ids

        return {
            "ct_latent": ct_latent,   # (n_ct_tokens, 1024) — raw pooled tokens
            "input_ids": input_ids,   # report token ids
        }
