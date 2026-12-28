"""Explicit numerical backend for the contestant image's pt_expt Trainer."""
from __future__ import annotations

import hashlib
import json
import math
import sys
from copy import deepcopy
from pathlib import Path


def _require(ok, reason):
    if not ok:
        raise ValueError("pt_expt native binding: " + reason)


def _bind_fields(requested, parsed, prefix):
    """Use the normalized values for every supplied non-model recipe field."""
    if isinstance(requested, dict):
        _require(isinstance(parsed, dict), prefix)
        out = {}
        for key, value in requested.items():
            _require(key in parsed, prefix + "." + key)
            out[key] = _bind_fields(value, parsed[key], prefix + "." + key)
        return out
    if isinstance(requested, list):
        _require(isinstance(parsed, (list, tuple)) and len(requested) == len(parsed), prefix)
        return [_bind_fields(a, b, prefix) for a, b in zip(requested, parsed)]
    _require(requested == parsed and isinstance(requested, bool) == isinstance(parsed, bool), prefix)
    return parsed


def check_model(model):
    elements = model.get("type_map", [])
    _require(len(elements) == 118 and len(set(elements)) == 118, "expected 118 elements")
    _require(model["descriptor"]["type"] == "dpa4c", "descriptor")
    _require(float(model["descriptor"]["rcut"]) == 6.0, "cutoff")


class NativeRequest:
    """One pt_expt train invocation. Only Trainer.run may consume its bound loop."""

    def __init__(self, input_json, finetune, output, options):
        self.input_path = Path(input_json).resolve(strict=True)
        self.checkpoint = Path(finetune).resolve(strict=True)
        self.output = Path(output).resolve(strict=True)
        self.options = dict(options)
        self._input = self.input_path.read_bytes()
        self._state = "pending"

    def __call__(self, trainer, config, finetune_model):
        _require(self._state == "pending", "duplicate trainer")
        self._state = "binding"
        _require(self.input_path.read_bytes() == self._input, "input changed")
        _require(Path(finetune_model).resolve(strict=True) == self.checkpoint, "finetune file")
        _require(self.output == Path.cwd().resolve(), "output directory")
        _require(trainer.display_in_training and trainer.timing_in_training, "display/timing")
        _require(not trainer.enable_ema and not trainer.change_bias_after_training, "EMA or bias update")
        _require(not trainer.enable_tf32 and trainer.start_step == 0, "precision or start step")
        raw = json.loads(self._input)
        check_model(raw["model"])
        check_model(config["model"])
        _require(raw["model"]["type_map"] == config["model"]["type_map"], "type map")
        effective = _bind_fields({k: v for k, v in raw.items() if k != "model"}, config, "input")
        effective["model"] = deepcopy(config["model"])
        training = effective["training"]
        fields = dict(numb_steps=trainer.num_steps, disp_freq=trainer.disp_freq,
                      save_freq=trainer.save_freq, save_ckpt=trainer.save_ckpt,
                      disp_file=trainer.disp_file)
        for k, value in fields.items():
            _require(training[k] == value, k)
            training[k] = value
        _require(training["save_ckpt"] == "model.ckpt", "checkpoint prefix")
        _require(trainer.num_steps > 0 and trainer.disp_freq > 0, "schedule")
        _require(len(trainer.training_data_by_task) == 1 and
                 all(x is not None for x in trainer.training_data_by_task.values()), "training data")
        _require(len(trainer.validation_data_by_task) == 1 and
                 all(x is not None for x in trainer.validation_data_by_task.values()), "validation data")
        self._state = "bound"

        def run():
            from .trainer import run_training

            _require(self._state == "bound", "duplicate execution")
            self._state = "running"
            _require(self.input_path.read_bytes() == self._input, "input changed after parse")
            print("[pt_expt_native] Trainer.run begin"
                  f" steps={trainer.num_steps} disp_freq={trainer.disp_freq}"
                  f" input_sha256={hashlib.sha256(self._input).hexdigest()}", file=sys.stderr, flush=True)
            result = run_training(input_json=str(self.input_path), pretrained_path=str(finetune_model),
                                  output_dir=str(self.output), pt_expt_config=effective, **self.options)
            _require(result["numb_steps"] == trainer.num_steps, "partial run")
            _require(all(math.isfinite(result[k]) and result[k] >= 0 for k in
                         ("total_train_s", "val_e_rmse", "val_f_rmse")), "invalid metrics")
            _require(result["total_train_s"] > 0, "empty training interval")
            ckpt = self.output / (trainer.save_ckpt + ".pt")
            _require(Path(result["ckpt_path"]).resolve(strict=True) == ckpt
                     and ckpt.is_file() and ckpt.stat().st_size > 0, "missing checkpoint")
            self._state = "finished"
            print("[pt_expt_native] Trainer.run complete"
                  f" steps={result['numb_steps']} engine={result['engine']} backend={result['backend']}",
                  file=sys.stderr, flush=True)

        return run

    def require_completion(self):
        _require(self._state == "finished", "dp returned without completing the selected backend")
