"""Image build step for the pinned DeepMD pt_expt Trainer source.

Expose an explicit, lexical training-backend selection API. The ordinary dp
entrypoint, argument processing, unselected trainer, clocks and freeze stay intact.
Only the contestant image should contain this change.
"""
from __future__ import annotations

import ast
import hashlib
import sys
from pathlib import Path

SOURCE_SHA256 = "c55be0f61d4e56012f3564ecc1cc220af489151e3115071bae9f054440724e19"

API = '''# Optional single-process training backend, explicitly selected by the caller.
from contextlib import contextmanager
from contextvars import ContextVar

_step_backend = ContextVar("deepmd.pt_expt.step_backend", default=None)


@contextmanager
def use_step_backend(factory):
    """Supply a trainer-owned numerical loop for this invocation only."""
    if not callable(factory) or _step_backend.get() is not None:
        raise RuntimeError("invalid or nested pt_expt backend selection")
    token = _step_backend.set(factory)
    try:
        yield
    finally:
        _step_backend.reset(token)


'''

PREPARE = '''        self._native_loop = None
        factory = _step_backend.get()
        if factory is not None:
            try:
                if (self.multi_task or self.is_distributed or init_model is not None
                        or restart_model is not None or finetune_model is None):
                    raise ValueError("native backend requires single-task finetuning")
                schedule = resolve_step_schedule(
                    training_params,
                    multi_task=self.multi_task,
                    model_keys=self.model_keys,
                    training_data=self.training_data_by_task,
                    epoch_length=self._epoch_length,
                    broadcast=self._broadcast_value_from_rank0,
                    rank=self.rank,
                )
                self.num_steps = schedule.num_steps
                self.model_prob = schedule.model_prob
                self.start_step = 0
                super().__init__(
                    TrainerConfig.from_training_params(
                        training_params,
                        num_steps=self.num_steps,
                        start_step=self.start_step,
                        restart_training=self.restart_training,
                    ),
                    rank_context=RankContext(rank=self.rank, world_size=self.world_size),
                )
                self._native_loop = factory(self, config, finetune_model)
                if not callable(self._native_loop):
                    raise TypeError("missing native training loop")
            except BaseException:
                self._close_data_systems()
                raise
            return

'''

EXECUTE = '''            if self._native_loop is not None:
                self._native_loop()
                return
'''


from pathlib import Path
TARGET=Path("/opt/dpa/runtime/deepmd/pt_expt/train/training.py")
PEERS={'/opt/dpa/runtime/deepmd/main.py': 'eb7e2ee7825d6c59183e36135effe1d54cbc7d643a4ade795a93dd0b95cfa9dd', '/opt/dpa/runtime/deepmd/pt_expt/entrypoints/main.py': '732cf3cf2772d6f5e33887f60c0549f4400038f951ebe46ae3c9da99aca9c67d'}
OUTPUT='7b38a36c92456b17a8e542d47327153e27a5cdea8cf3cba7e7da3b810543fb18'
def transformed(data):
    if hashlib.sha256(data).hexdigest()!=SOURCE_SHA256:
        raise ValueError("runtime input drift")
    inserts={1608: 'API', 1715: 'PREPARE', 2967: 'EXECUTE'}
    parts={"API":API.encode(),"EXECUTE":EXECUTE.encode(),"PREPARE":PREPARE.encode()}
    out=b"".join((parts[inserts[i]] if i in inserts else b"")+line for i,line in enumerate(data.splitlines(True),1))
    if hashlib.sha256(out).hexdigest()!=OUTPUT:
        raise ValueError("runtime output drift")
    compile(out,str(TARGET),"exec",dont_inherit=True)
    return out


# Independent change disclosure. This does not replace or modify the upstream checks.
import json
CANONICAL_SHA = "a99d44672824ff8309a0105d56d8e0990cadbaab08884e0abba68ca37193a773"
ROOT = Path("/opt/dpa/runtime")
RECORD = ROOT / "source-metadata/runtime-canonical.json"


def verify_runtime_change(after):
    record = RECORD.read_bytes()
    if hashlib.sha256(record).hexdigest() != CANONICAL_SHA:
        raise ValueError("baseline inventory changed")
    entries = json.loads(record)
    if len(entries) != 906 or len(dict(entries)) != 906:
        raise ValueError("non-unique or incomplete baseline inventory")
    trainer = TARGET.relative_to(ROOT).as_posix()
    if dict(entries).get(trainer) != SOURCE_SHA256:
        raise ValueError("baseline trainer identity")
    observed = []
    for name, baseline in entries:
        file = ROOT / name
        if Path(name).is_absolute() or ".." in Path(name).parts:
            raise ValueError("invalid baseline member")
        expected = OUTPUT if after and name == trainer else baseline
        actual = hashlib.sha256(file.read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError("runtime member differs from disclosed scope: " + name)
        if actual != baseline:
            observed.append(name)
    if observed != ([trainer] if after else []):
        raise ValueError("unexpected runtime delta")
    print("DPA_RUNTIME_DISCLOSURE", "after" if after else "before",
          "manifest", CANONICAL_SHA, "unchanged", len(entries)-len(observed),
          "changed", len(observed), "target", trainer,
          "original", SOURCE_SHA256, "expected", OUTPUT if after else SOURCE_SHA256, flush=True)

if __name__=="__main__":
    if sys.argv[1:]!=[str(TARGET)] or TARGET.resolve(strict=True)!=TARGET or TARGET.stat().st_nlink!=1:
        raise ValueError("trainer path")
    for name,pin in PEERS.items():
        p=Path(name)
        if p.resolve(strict=True)!=p or hashlib.sha256(p.read_bytes()).hexdigest()!=pin:
            raise ValueError("CLI identity")
    verify_runtime_change(False)
    data=transformed(TARGET.read_bytes())
    TARGET.write_bytes(data)
    if TARGET.read_bytes()!=data:
        raise IOError("runtime write verification")
    verify_runtime_change(True)
    print("PT_EXPT_TRAINER_BUILD",SOURCE_SHA256,OUTPUT)
