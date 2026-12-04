import .cli;
import .platform.windows as platform;

fn main(): i32 {
    platform.install();
    return cli.run();
}
