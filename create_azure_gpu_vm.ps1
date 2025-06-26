# 1. Install & import the Az PowerShell module (if you haven’t already)
# Run your PowerShell session as Administrator
Install-Module -Name Az -Scope AllUsers -Repository PSGallery -Force
Import-Module Az.Accounts

# 2. Sign in to Azure
Connect-AzAccount

# 3. Create a resource group
$rgName   = "tinytransformer-rg"
$location = "EastUS"  # Change to your preferred region
New-AzResourceGroup -Name $rgName -Location $location

# 4. Define VM parameters
$vmName      = "tinytransformer-gpu-vm"
$vmSize      = "Standard_NC4as_T4_v3"

# 5. Create admin credentials
# 1) Prompt for the user name
$user = Read-Host -Prompt "Enter the VM admin user name"

# 2) Prompt for the password (input will be masked)
$pwSecure = Read-Host -Prompt "Enter the VM admin password" -AsSecureString

# 3) Build the PSCredential object
$cred = [PSCredential]::new($user, $pwSecure)

# 6. Create the VM (auto-creates VNet, Subnet, NSG).  
#    Open SSH (22) and Jupyter (8888) ports in the NSG.
New-AzVm `
  -ResourceGroupName $rgName `
  -Name $vmName `
  -Location $location `
  -ImageName "Canonical:UbuntuServer:18.04-LTS:latest" `
  -Size $vmSize `
  -Credential $cred `
  -OpenPorts 22,8888

# 7. Get the public IP to SSH in
$publicIp = (Get-AzPublicIpAddress -ResourceGroupName $rgName -Name "${vmName}PublicIP").IpAddress
Write-Host "VM is ready. SSH to: `ssh $($cred.UserName)@$publicIp`"