# MechCast

**MechCast: LLM-Elicited Mechanistic Semantic Fusion for Multivariate Bioprocess Forecasting**

**In progress · Target: [KDD AI for Sciences Track](https://kdd2027.kdd.org/ai4sciences-track-call-for-papers/). Not yet submitted.**

**Canonical project repository.** This work is in preparation for the KDD AI for Sciences Track and has not been submitted. GreyFerm-LLM and VarBridge are earlier names; legacy repository links point here.

[Project page](https://joss0623.github.io/projects/mechcast/) · [Research homepage](https://joss0623.github.io/)

[Working manuscript](paper/manuscript.pdf)

## Overview

MechCast prepares LLM-elicited variable-specific mechanistic descriptions offline and caches their frozen text representations. During forecasting, evolving numerical states, target semantics and forecast-step information condition expert predictions and their fusion.

![Method overview](assets/method.png)

## Research focus

- LLM-elicited mechanistic semantics
- Variable-specific knowledge
- Conditional expert fusion
- Bioprocess forecasting

## Implementation

The `code/` directory contains the available research implementation snapshot. Main entry points:

- [`code/models/KIBR_PatchTST_BoundMechanism.py`](code/models/KIBR_PatchTST_BoundMechanism.py)
- [`code/scripts/run_efp_bound_mechanisms.py`](code/scripts/run_efp_bound_mechanisms.py)
- [`code/scripts/run_cho_bound_mechanisms.py`](code/scripts/run_cho_bound_mechanisms.py)

Framework modules, dataset readers, and supporting experiments are kept with the model. Prepare the required datasets and pretrained language-model weights separately; these are not bundled with the code. Dataset locations and experiment defaults in the original scripts need to be set for your environment.

Install PyTorch for your hardware, then install the recorded dependencies:

```bash
cd code
pip install -r requirements.txt
```

Inspect the available training arguments before configuring your dataset:

```bash
cd code
python run.py --help
```

## Snapshot and verification

`release-manifest.json` records the SHA-256 of each released source file. This release was checked for Python syntax and obvious embedded credentials; it has not been retrained or certified to reproduce every paper table on a new machine.

## Acknowledgments and license

The implementation builds on existing forecasting research libraries. Original license notices are retained inside `code/`. Upstream sources include [Time-Series-Library](https://github.com/thuml/Time-Series-Library) and [AutoTimes](https://github.com/thuml/AutoTimes). The paper and figures retain their respective authors' rights.

## Consolidated development history

The former `Joss0623/AutoTimes` research fork is preserved in the [legacy/autotimes branch](https://github.com/Joss0623/MechCast/tree/legacy/autotimes), including its original upstream history and personal bioprocess adaptations. It is an earlier development snapshot, while `main` contains the current MechCast release. The merge preserves the legacy history without replacing the current model implementation.

The upstream AutoTimes implementation and license remain credited in the preserved branch: [thuml/AutoTimes](https://github.com/thuml/AutoTimes).

The former `Joss0623/GreyFerm-LLM` predecessor and its full Git history are preserved in the [legacy/greyferm-llm branch](https://github.com/Joss0623/MechCast/tree/legacy/greyferm-llm). MechCast is the single maintained project for this work.
