"""Application entry point and environment verification for Battery Degradation & Second-Life Intelligence System."""

import importlib
from pathlib import Path

PROJECT_NAME = "Battery Degradation & Second-Life Intelligence System"
PROJECT_ROOT = Path(__file__).resolve().parent

REQUIRED_DIRECTORIES = [
    "data/raw",
    "data/processed",
    "data/external",
    "notebooks",
    "models",
    "outputs/plots",
    "outputs/reports",
    "outputs/predictions",
    "src",
    "backend",
    "frontend",
    "tests",
]

REQUIRED_PACKAGES = [
    "numpy",
    "pandas",
    "scipy",
    "matplotlib",
    "seaborn",
    "sklearn",
    "plotly",
    "joblib",
    "fastapi",
    "uvicorn",
    "pydantic",
    "streamlit",
    "requests",
    "pytest",
]


def verify_directories() -> list[str]:
    """Return a list of expected project directories that are missing."""
    missing = []
    for relative_path in REQUIRED_DIRECTORIES:
        if not (PROJECT_ROOT / relative_path).is_dir():
            missing.append(relative_path)
    return missing


def verify_packages() -> dict[str, str]:
    """Import each required package and return a mapping of package name to version or error."""
    results: dict[str, str] = {}
    for package_name in REQUIRED_PACKAGES:
        try:
            module = importlib.import_module(package_name)
            version = getattr(module, "__version__", "installed")
            results[package_name] = str(version)
        except Exception as exc:
            results[package_name] = f"ERROR: {exc}"
    return results


def main() -> int:
    """Run startup environment checks and print a readable status summary."""
    print(f"=== {PROJECT_NAME} ===")
    print(f"Project root: {PROJECT_ROOT}")

    missing_dirs = verify_directories()
    if missing_dirs:
        print(f"\n[WARN] Missing directories: {', '.join(missing_dirs)}")
    else:
        print("\n[OK] All required directories exist.")

    print("\nChecking required Python packages:")
    package_results = verify_packages()
    has_errors = False
    for name, status in package_results.items():
        if status.startswith("ERROR:"):
            has_errors = True
            print(f"  [FAIL] {name}: {status}")
        else:
            print(f"  [OK]   {name} ({status})")

    if missing_dirs or has_errors:
        print("\nEnvironment check failed. Please resolve the issues above.")
        return 1

    print("\nEnvironment check passed. Ready for Phase 2 (Dataset understanding).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
