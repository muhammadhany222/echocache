# Azure resources (Cloud Shell, 14 Dec 2026) — evidence for report Section IV
```bash
az provider register --namespace Microsoft.Compute   # + Microsoft.Network
az storage account create -g rg-echocache -n echocache30526 -l swedencentral --sku Standard_LRS \
  --kind StorageV2 --access-tier Hot --allow-blob-public-access false --min-tls-version TLS1_2
az storage container create -n echocache --connection-string "<conn>"
az vm create -g rg-echocache -n vm-echocache -l swedencentral --image Ubuntu2204 \
  --size Standard_D4s_v5 --os-disk-size-gb 64 --admin-username mohamed --generate-ssh-keys --public-ip-sku Standard
```
Azure OpenAI (Foundry `echocache-foundry`): gpt-4o-mini deployment refused — "Insufficient quota" (free trial). Hence Ollama on the VM.
