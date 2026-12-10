"""On-demand deployment guidance for the assistant."""

from typing import Literal

DeploymentGuideTopic = Literal[
    "standard_deploy", "pd_disaggregation", "compatibility_rules", "backend_parameters"
]

DEPLOYMENT_GUIDES = {
    "standard_deploy": (
        "1. Use get_resources to select a deployable cluster and inspect its full GPU "
        "inventory. Use get_inference_backends for its supported backend and versions. "
        "Use get_model_files to check the location and state of cached files.\n"
        "2. Search the catalog, then get_catalog_specs for the target cluster. Use "
        "model_set_id with the returned spec_index, including when name is empty. "
        "For Hugging Face or ModelScope pass the exact repo_id and optional filename "
        "(required for selecting a specific GGUF file). For worker-local files set "
        "source=local_path and pass the path as seen by the worker. The exact worker "
        "and GPU IDs come from get_resources. A cached file on one worker doesn't "
        "establish that the other workers have the file.\n"
        "3. Evaluate the intended configuration, then propose_deployment. Use a new "
        "name for a conflicting model or automatic route. Add only requested flag "
        "overrides. Report the estimates and warnings alongside the card. Static "
        "placement does not test downloads, container startup, cache connections, "
        "inference or throughput. Observe the deployment after user confirmation."
    ),
    "pd_disaggregation": (
        "Consider PD when prefill and decode have materially different load or latency "
        "requirements and have suitable accelerators and a fast KV transfer path. "
        "Prefer a standalone deployment for a single-GPU or small workload unless "
        "there is a reason to measure PD. Call resolve_pd_modes for the cluster and "
        "backend and get_cluster_topology before selecting a gather layer. Pick an "
        "explicit vendor if several partitions can host the group.\n"
        "Set config.disaggregation.mode and explicit roles.prefill, roles.decode "
        "and roles.router. Put counts on the roles and leave top-level replicas=1. "
        "For a managed mode use a router with replicas=1 and omit its backend to "
        "use the recipe's router, or specify a registered independent router backend. "
        "Use the selected router's tunable_args and avoid its platform_owned_flags. "
        "Custom mode requires manually configured connectivity. A group without "
        "a router does not register a GPUStack serving endpoint.\n"
        "Role backend_parameters replace the entire inherited flag list. Keep "
        "engine settings used for pairing (including TP and the KV layout) "
        "consistent with the selected recipe. Do not configure lora_list or "
        "scaling_schedule for PD. For a configuration change that requires "
        "rebuilding the group, plan Stop then Start with confirmation."
    ),
    "compatibility_rules": (
        "Match engine, precision and GPU architecture with the backend catalog and "
        "the target cluster's live device information. For NVIDIA, native FP8 "
        "typically requires SM 8.9+, and the platform's SGLang NVIDIA GPU filter "
        "requires SM 8.0+. FP8 support below SM 8.9 depends on the actual engine "
        "and kernels. If uncertain, warn and consider a supported checkpoint in "
        "BF16, AWQ or GPTQ. On Ascend, check the SoC/CANN combination and available "
        "backend versions for MindIE and vLLM-Ascend. A managed Ascend PD recipe "
        "applies to its declared backend only. Check the selected PD recipe and "
        "cache provider before enabling shared KV cache. Models with hybrid "
        "attention may require different local cache settings or have unsupported "
        "shared-cache integrations.\n"
        "Static sizing estimates weights, KV capacity and overhead. As a rough "
        "check, weights use parameter count times bytes per parameter, with "
        "additional runtime and quantization metadata. KV use grows with context "
        "and concurrency. Compare evaluation's bytes/GiB per replica or per PD "
        "role. Standalone evaluation sizes one replica. Aggregate free VRAM "
        "does not prove that the requested replicas pack onto the available GPUs."
    ),
    "backend_parameters": (
        "Supply config.parameters as a map from exact flag name to a list of argv "
        "values. Use [] for a switch and null to remove the flag. Use flag names "
        "for the selected backend and version. For vLLM, common examples are "
        "--max-model-len, --tensor-parallel-size and --gpu-memory-utilization. "
        "For SGLang, check --context-length, --tp and --mem-fraction-static. "
        "MindIE uses its own version-specific settings, such as --max-seq-len; "
        "verify the selected release's argument format. VoxBox serves audio "
        "models and does not use LLM context or tensor-parallel flags.\n"
        "Keep catalog parser flags unless explicitly changing them. GPUStack "
        "owns serving settings such as --port, --api-key and --served-model-name; "
        "leave them unset. Do not supply credentials in chat. For PD, keep "
        "platform-owned peer flags unset and check the selected mode's router "
        "metadata before adding router flags."
    ),
}
