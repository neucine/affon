import { ComputeError, Provider } from tensor;
import .platform.cpu as cpu_platform;
import { ProviderHooks } from .platform.provider;

var selected_hooks: ?ProviderHooks = none;

pub fn configure(hooks: ProviderHooks): void {
    selected_hooks = hooks;
}

fn active(): ProviderHooks {
    if selected_hooks is hooks {
        return hooks;
    }
    return cpu_platform.hooks();
}

pub fn available(device: string): bool {
    const hooks = active();
    const check = hooks.available;
    return check(device);
}

pub fn provider_for_device(device: string, ordinal: u32
): Provider ! ComputeError {
    const hooks = active();
    const create = hooks.provider_for_device;
    return try create(device, ordinal);
}

pub fn report_error(device: string): void {
    const hooks = active();
    const report = hooks.report_error;
    report(device);
}
