import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch

from replication.flare_degradation import CONDITIONS, FLAREDegradation, SPECIFICATION
from replication.flare_enhancement import FLAREEnhancer
from replication.integrity import SEED, file_hash, write_json
from replication.minutiae_experiment import save_points
from replication.minutiae_restoration import MinutiaeUNet, conditioning_input, decode, nist_points
from replication.nbis import NBIS, parse_xyt
from replication.simulation import Simulation

REPO = Path(__file__).resolve().parent.parent
WIDTHS = (80, 160, 304, 608)
BID_SHA256 = "c54fde9e724f04ddcca78e2f385cb8c576d169df4b2dbf00a5dd3c9fa2cbb449"
FVC_SHA256 = "075db0d32b5da7de872eb0714f6a873e04b1cba4f59d0aa678d7196e4611b4e5"
METHODS = ("raw", "flare_unetenh", "flare_priorenh", "CGMR_C")


def verify_models(root: Path) -> dict:
    catalog = json.loads((REPO / "models/manifest.json").read_text())
    for name, record in catalog.items():
        path = root / name
        if not path.is_file():
            raise FileNotFoundError(f"Missing model {path}. Run git lfs pull; see README.")
        if file_hash(path) != record["sha256"]:
            raise ValueError(f"Model hash mismatch: {path}. Check Git LFS and official downloads.")
    return catalog


def output_root(output: Path, inputs: list[Path]) -> Path:
    resolved = output.resolve()
    if output.is_symlink() or resolved == REPO or REPO in resolved.parents:
        raise ValueError("Store generated fingerprint artifacts outside the Git checkout.")
    for source in inputs:
        source = source.resolve()
        if source == resolved or source in resolved.parents or resolved in source.parents:
            raise ValueError(f"Output directory overlaps an input: {source}")
    resolved.mkdir(parents=True, exist_ok=True)
    return resolved


def nbis_at(root: Path) -> NBIS:
    for name in ("mindtct", "bozorth3"):
        path = root / "bin" / name
        if not path.is_file():
            raise FileNotFoundError(f"Missing NBIS executable: {path}. See installation instructions.")
    return NBIS(root)


def simulation_at(bid: Path, mnist: Path) -> Simulation:
    engine = FLAREDegradation(bid, mnist, BID_SHA256)
    if len(engine.backgrounds) != 28800:
        raise ValueError("Expected the complete 28,800-background BID pool.")

    def apply(image, relative, family, severity, seed):
        if severity != ("none" if family == "identity" else "full"):
            raise ValueError("Only original and the seven fixed degraded conditions are supported.")
        return engine.degrade(image, relative, family, seed)

    return Simulation((("identity", "none"),) + tuple((name, "full") for name in CONDITIONS), {
        "specification": SPECIFICATION, "BID_sha256": BID_SHA256,
        "MNIST_sha256": file_hash(mnist), "seed": SEED,
    }, apply)


def protocol(work: Path, value: dict) -> None:
    write_json(work / "protocol.json", {
        **value, "python": platform.python_version(), "torch": torch.__version__,
        "numpy": np.__version__, "seed": SEED,
        "libraries": {name: version(name) for name in
                      ("Pillow", "scipy", "opencv-python-headless", "PyYAML", "kornia")},
        "python_sources": {str(path.relative_to(REPO)): file_hash(path)
                           for directory in ("cgmr", "replication", "third_party/flare")
                           for path in sorted((REPO / directory).rglob("*.py"))},
    })


class Processor:
    def __init__(
        self, method: str, models: Path, flare_source: Path, device: str,
        trained_root: Path | None = None,
    ) -> None:
        self.method, self.device = method, device
        self.model = None
        self.enhancer = None
        self.confidence = None
        self.weight_sha256 = None
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable. Use --device cpu for inference, or install CUDA PyTorch.")
        if method in ("CGMR_C", "CGMR_D"):
            filename = "consensus.pt" if method == "CGMR_C" else "reference.pt"
            self.confidence = 0.2 if method == "CGMR_C" else 0.4
            checkpoint = models / "cgmr" / filename
            if trained_root is not None:
                completion = json.loads((trained_root / "training_completion.json").read_text())
                calibration = json.loads((trained_root / "prediction_calibration.json").read_text())
                expected_arm = "consensus_full" if method == "CGMR_C" else "reference_full"
                checkpoint = trained_root / "selected.pt"
                if (completion["supervision_variant"] != expected_arm
                        or completion["selected_sha256"] != file_hash(checkpoint)
                        or calibration["model_sha256"] != file_hash(checkpoint)
                        or calibration["test_data_used"]):
                    raise ValueError("Retrained model/validation selector provenance differs.")
                self.confidence = float(calibration["threshold"])
            self.weight_sha256 = file_hash(checkpoint)
            self.model = MinutiaeUNet(WIDTHS)
            state = torch.load(checkpoint, map_location="cpu", weights_only=True)
            self.model.load_state_dict(state, strict=True)
            self.model.to(device).eval().requires_grad_(False)
        elif method.startswith("flare_"):
            self.enhancer = FLAREEnhancer(method, flare_source, models / "flare", flare_source, device=device)
        elif method != "raw":
            raise ValueError(f"Unsupported method: {method}")

    def extract(self, image: np.ndarray, template: Path, nbis: NBIS) -> int:
        metadata = {
            "input_sha256": hashlib.sha256(np.ascontiguousarray(image).tobytes()).hexdigest(),
            "shape": list(image.shape), "method": self.method, "device": self.device,
            "confidence": self.confidence, "weight_sha256": self.weight_sha256,
            "nbis": nbis.hashes,
        }
        record_path = template.with_suffix(".json")
        if record_path.exists():
            record = json.loads(record_path.read_text())
            if (record["configuration"] != metadata
                    or record["template_sha256"] != file_hash(template)):
                raise ValueError(f"Template input/model/checksum changed: {template}")
        else:
            if self.model is not None:
                if self.confidence is None:
                    raise RuntimeError("CGMR inference is missing its locked confidence.")
                with torch.no_grad():
                    inputs = conditioning_input(image, np.empty((0, 4), dtype=np.float32), 0, "image_only")
                    prediction = self.model(inputs[None].to(self.device))[0]
                save_points(template, nist_points(decode(prediction, image.shape, self.confidence), image.shape))
            else:
                processed = self.enhancer(image) if self.enhancer is not None else image
                directory = template.parent / "nbis" / template.stem
                nbis.extract(processed, directory)
                save_points(template, parse_xyt(directory / "template.xyt"))
            write_json(record_path, {"configuration": metadata, "template_sha256": file_hash(template)})
        return len(parse_xyt(template))

    def verify(self) -> None:
        if self.enhancer is not None:
            self.enhancer.verify_frozen()
