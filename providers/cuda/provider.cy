import { ComputeError } from compute_core.lib;
import compute_core.lib as compute;
import compute_core_cuda.cuda;

pub fn provider_for_device(device: string, ordinal: u32
): compute.Provider ! ComputeError {
    if device == "cuda" {
        return cuda.cuda_provider(ordinal);
    }
    if device == "metal" {
        return try compute.provider_for_target(compute.metal_target(ordinal));
    }
    throw ComputeError.invalid_value;
}

pub fn available(device: string): bool {
    if device == "cuda" {
        return cuda.available_on_this_host();
    }
    return false;
}

pub fn report_error(device: string): void {
    if device == "cuda" {
        cuda.report_error();
    }
}
