import { ComputeError, Provider } from tensor;
import .platform;
import { ProviderHooks } from .platform.provider;
import .platform.cuda;

fn available(device: string): bool {
    return cuda.available(device);
}

fn provider_for_device(device: string, ordinal: u32
): Provider ! ComputeError {
    return try cuda.provider_for_device(device, ordinal);
}

fn report_error(device: string): void {
    cuda.report_error(device);
}

pub fn install(): void {
    platform.configure(ProviderHooks {
        available: available,
        provider_for_device: provider_for_device,
        report_error: report_error
    });
}
