import { ComputeError } from compute_core.lib;
import compute_core.lib as compute;

pub fn provider_for_device(device: string, ordinal: u32
): compute.Provider ! ComputeError {
    if device == "metal" {
        return try compute.provider_for_target(compute.metal_target(ordinal));
    }
    if device == "cuda" {
        return try compute.provider_for_target(compute.cuda_target(ordinal));
    }
    throw ComputeError.invalid_value;
}

pub fn available(device: string): bool {
    const ignored = device;
    return false;
}

pub fn report_error(device: string): void {
    const ignored = device;
}
