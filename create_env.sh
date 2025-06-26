#!/bin/bash

# Default parameters
ENV_NAME="tiny_transformer_env"
REQUIREMENTS_FILE="./requirements.txt"
PYTHON_VERSION="3.11"

# Parse optional parameters
while [[ "$#" -gt 0 ]]; do
    case $1 in
        --envName) ENV_NAME="$2"; shift ;;
        --requirementsFile) REQUIREMENTS_FILE="$2"; shift ;;
        --pythonVersion) PYTHON_VERSION="$2"; shift ;;
        *) echo "Unknown parameter passed: $1"; exit 1 ;;
    esac
    shift
done

# Function to check if Conda is installed
check_conda_installed() {
    if ! command -v conda &> /dev/null; then
        echo "Conda is not installed or not in PATH. Please install Conda and try again." >&2
        exit 1
    fi
}

# Function to filter requirements file
filter_requirements_file() {
    local input_file="$1"
    local temp_file
    temp_file=$(mktemp)

    grep -Ev "^-e\s|^#" "$input_file" > "$temp_file" || {
        echo "Failed to filter requirements file." >&2
        exit 1
    }

    echo "$temp_file"
}

# Function to install dependencies
install_dependencies() {
    local env_name="$1"
    local req_file="$2"

    local filtered_reqs
    filtered_reqs=$(filter_requirements_file "$req_file")

    while IFS= read -r package; do
        package=$(echo "$package" | xargs)  # trim
        if [ -n "$package" ]; then
            echo -e "\033[0;36mInstalling package: $package\033[0m"
            conda install -n "$env_name" "$package" -y -q 2>/dev/null

            if [ $? -ne 0 ]; then
                echo -e "\033[0;33mPackage '$package' not found in Conda. Attempting to install with pip...\033[0m"
                conda run -n "$env_name" pip install "$package"
            fi
        fi
    done < "$filtered_reqs"

    rm -f "$filtered_reqs"
}

# Function to install editable packages
install_editable_packages() {
    local env_name="$1"
    local req_file="$2"

    grep -E "^-e\s" "$req_file" | grep -v "^#" | while IFS= read -r line; do
        package_path=$(echo "$line" | sed -E 's/^-e\s*//')
        echo -e "\033[0;32mInstalling editable package from path: $package_path\033[0m"
        conda run -n "$env_name" pip install -e "$package_path"
    done
}

# Function to create Conda environment
create_conda_environment() {
    local env_name="$1"
    local req_file="$2"
    local python_version="$3"

    echo -e "\033[0;33mChecking if environment '$env_name' exists...\033[0m"
    if conda env list | grep -q "^$env_name\s"; then
        echo -e "\033[0;36mEnvironment '$env_name' already exists. Skipping creation.\033[0m"
    else
        echo -e "\033[0;32mCreating Conda environment '$env_name' with Python $python_version...\033[0m"
        conda create -n "$env_name" python="$python_version" -y
    fi

    if [ -f "$req_file" ]; then
        echo -e "\033[0;32mInstalling dependencies from '$req_file'...\033[0m"
        install_dependencies "$env_name" "$req_file"
        install_editable_packages "$env_name" "$req_file"
    else
        echo -e "\033[0;33mRequirements file '$req_file' not found. Skipping dependency installation.\033[0m"
    fi

    echo -e "\033[0;32mConda environment setup complete!\033[0m"
}

# Function to set up notebook cleaner
setup_notebook_cleaner() {
    conda run -n "$ENV_NAME" pip install nbstripout pre-commit
    conda run -n "$ENV_NAME" nbstripout --install
    conda run -n "$ENV_NAME" pre-commit install
}

# Main logic
check_conda_installed
create_conda_environment "$ENV_NAME" "$REQUIREMENTS_FILE" "$PYTHON_VERSION"
setup_notebook_cleaner