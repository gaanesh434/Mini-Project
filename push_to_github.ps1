Param(
    [string]$RemoteUrl = 'https://github.com/gaanesh434/Mini-Project.git',
    [switch]$Force
)

Write-Host "Preparing to push project to $RemoteUrl`n"

function ExitWith($msg, $code=1){ Write-Error $msg; exit $code }

# Ensure git is available
try{
    git --version > $null 2>&1
} catch {
    ExitWith "Git is not installed or not on PATH. Install Git and retry."
}

$cwd = Get-Location
Write-Host "Working directory: $cwd"

# Initialize repo if needed
if (!(Test-Path .git)){
    Write-Host "Initializing git repository..."
    git init
}

# Add all files
Write-Host "Staging files..."
git add .

# Commit (allow empty if nothing changed)
try{
    git commit -m "Add Advisor AI MVP frontend, ingest script, README" -q
} catch {
    Write-Host "No changes to commit or commit failed; continuing..."
}

# Ensure branch main
git branch -M main 2>$null | Out-Null

# Configure remote
$existing = $null
try{ $existing = git remote get-url origin 2>$null } catch {}

if ($existing){
    if ($existing -ne $RemoteUrl){
        if ($Force){
            Write-Host "Overwriting existing remote origin ($existing) with $RemoteUrl"
            git remote remove origin
            git remote add origin $RemoteUrl
        } else {
            Write-Host "Remote 'origin' already set to: $existing"
            $answer = Read-Host "Replace it with $RemoteUrl? (y/N)"
            if ($answer -eq 'y'){
                git remote remove origin
                git remote add origin $RemoteUrl
            } else {
                Write-Host "Aborting push; remote unchanged."; exit 0
            }
        }
    } else {
        Write-Host "Remote 'origin' already configured to $RemoteUrl"
    }
} else {
    Write-Host "Adding remote origin -> $RemoteUrl"
    git remote add origin $RemoteUrl
}

Write-Host "Pushing to remote..."
try{
    git push -u origin main
    Write-Host "Push complete."
} catch {
    Write-Error "Push failed. Try authenticating with GitHub CLI (gh auth login) or ensure your credentials/PAT are valid."
    exit 1
}
