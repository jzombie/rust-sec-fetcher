pub fn is_development_mode() -> bool {
    is_development_profile(std::env::var("CARGO_PROFILE").ok().as_deref())
}

fn is_development_profile(profile: Option<&str>) -> bool {
    profile == Some("dev")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_is_development_mode_default_false() {
        // Pure check: no profile (env unset) is not development mode.
        // Tests must not mutate the shared `CARGO_PROFILE` process env:
        // Rust runs tests on multiple threads and env vars are global,
        // so set-then-remove races with parallel tests reading the same
        // var (flaky failure observed on Windows CI).
        assert!(!is_development_profile(None));
    }

    #[test]
    fn test_is_development_mode_with_dev_profile() {
        assert!(is_development_profile(Some("dev")));
    }

    #[test]
    fn test_is_development_mode_with_release_profile() {
        assert!(!is_development_profile(Some("release")));
    }
}
