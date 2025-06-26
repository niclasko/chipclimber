# 1. Install & import the Az PowerShell module (if you haven’t already)
Install-Module -Name Az -Scope CurrentUser -Repository PSGallery -Force
Import-Module Az

# 2. Sign in to Azure
Connect-AzAccount

# 3. Create a resource group
$rgName   = "nesdb-rg"
$location = "EastUS"
New-AzResourceGroup -Name $rgName -Location $location

# 4. Define VM parameters
$vmName      = "nesdb-gpu-vm"
$vmSize      = "Standard_NC6s_v3"    # NVIDIA V100
$imageOffer  = "UbuntuLTS"
$imageSku    = "18.04-LTS"

# 5. Create admin credentials
#    This will prompt you for a username & password
$cred = Get-Credential -Message "Enter local admin username/password for the VM"

# 6. Create the VM (auto-creates VNet, Subnet, NSG).  
#    Open SSH (22) and Jupyter (8888) ports in the NSG.
New-AzVm `
  -ResourceGroupName $rgName `
  -Name $vmName `
  -Location $location `
  -ImageName "$imageOffer:$imageOffer:$imageSku:latest" `
  -Size $vmSize `
  -Credential $cred `
  -OpenPorts 22,8888

# 7. Get the public IP to SSH in
$publicIp = (Get-AzPublicIpAddress -ResourceGroupName $rgName -Name "${vmName}PublicIP").IpAddress
Write-Host "VM is ready. SSH to: `ssh $($cred.UserName)@$publicIp`"