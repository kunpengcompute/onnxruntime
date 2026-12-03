# FAQs and Troubleshooting Cases

<!-- md-trans-meta sourceCommit=ae2d8434de43e423ba87b64d8d74e1156bbc446d translatedAt=2026-11-30T08:58:34.403Z pushedAt=2026-12-01T01:07:09.484Z -->

This document provides frequently asked questions and troubleshooting cases for ONNX Runtime, covering topics such as ONNX Runtime installation.

## ONNX Runtime Installation

### Target "onnxruntime_pybind11_state" not found During ONNX Runtime Compilation

#### Symptom

When building ONNX Runtime from source, the error `Target "onnxruntime_pybind11_state" not found` might be reported. The details are as follows.

```bash
CMake Error at onnxruntime_python.cmake:214 (target_link_libraries):
  Target "onnxruntime_pybind11_state" links to:

    Python::NumPy

  but the target was not found.  Possible reasons include:

    * There is a typo in the target name.
    * A find_package call is missing for an IMPORTED target.
    * An ALIAS target is missing.
```

#### Key Process and Root Cause Analysis

This error occurs because python3-devel is not installed in the system, so the dependency package referenced by the symlink used during the build does not exist.

#### Conclusion, Solution, and Effects

Install python3-devel in the system.

```bash
# Verify that python3-devel is not installed
rpm -q python3-devel

# Install
yum install -y python3-devel
```

After installing python3-devel, rebuild ONNX Runtime. The error should no longer occur.

## Change History

| Version | Date | Description |
| ---- | ---- | ---- |
| 01 | 2026-12-30 | This is the first official release. |
