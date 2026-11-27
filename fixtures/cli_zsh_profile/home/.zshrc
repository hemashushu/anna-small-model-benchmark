# User Zsh Configuration (Broken!)
# Bug 1: Overwrites PATH without preserving $PATH
export PATH="/opt/custom/bin"

# Bug 2: Invalid spaces around '=' in alias
alias ll = 'ls -la'

# Bug 3: Unclosed double quote in prompt export
export MY_WELCOME="Welcome back to Zsh
