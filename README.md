# CS433_project2_roche
This project aims to benchmark existing single-cell RNA-seq simulators, such as Splatter, SERGIO, and dyngen, by evaluating how closely their simulated data resemble real experimental datasets by inputting different gene regulatory network. We will systematically compare simulated and real data across key statistical and biological properties, including gene expression distributions, gene–gene correlations, and cell population heterogeneity. The goal is to assess the realism of different simulation frameworks and identify their strengths and limitations in reproducing real single-cell transcriptomic data, by inputing differet gene regulatory neural network structure.

## Downloading the dataset from Dryad

The dataset is hosted on [Dryad](https://datadryad.org/) and can be accessed through the Dryad API using OAuth 2.0 client credentials.

**Dataset DOI:** `10.5061/dryad.rjdfn2zh3`

The download procedure below retrieves the dataset files and keeps only the `.h5ad` files required for the single-cell RNA-sequencing analysis.

### 1. Connect to the EPFL HPC cluster

Connect to the cluster from a local terminal:

```bash
ssh username@izar.hpc.epfl.ch
```

Navigate to the project directory:

```bash
cd "your_project_directory"
```

### 2. Create a Python environment for downloading

Create a dedicated Conda environment:

```bash
conda create -n download python=3.11 -y
conda activate download
```

Install the required packages:

```bash
pip install requests tqdm
```

### 3. Obtain Dryad API credentials

Dryad uses OAuth 2.0 authentication to authorize API requests.

1. Create or log in to a Dryad account.
2. Obtain API client credentials (`client_id` and `client_secret`) through the Dryad API/developer access process.
3. Keep these credentials private. Do not commit them to the project repository.

Configure the credentials as environment variables:

```bash
export DRYAD_CLIENT_ID="YOUR_CLIENT_ID"
export DRYAD_CLIENT_SECRET="YOUR_CLIENT_SECRET"
```

For convenience, credentials can be stored in a private configuration file:

```bash
nano ~/.dryad_credentials
```

Add:

```bash
export DRYAD_CLIENT_ID="YOUR_CLIENT_ID"
export DRYAD_CLIENT_SECRET="YOUR_CLIENT_SECRET"
```

Restrict access to this file:

```bash
chmod 600 ~/.dryad_credentials
```

Load the credentials whenever needed:

```bash
source ~/.dryad_credentials
```

### 4. Obtain an OAuth access token

The access token is obtained from the Dryad OAuth endpoint using the client credentials:

```python
import os
import requests

token_url = "https://datadryad.org/oauth/token"

response = requests.post(
    token_url,
    data={
        "grant_type": "client_credentials",
        "client_id": os.environ["DRYAD_CLIENT_ID"],
        "client_secret": os.environ["DRYAD_CLIENT_SECRET"],
    },
    timeout=30,
)

response.raise_for_status()

access_token = response.json()["access_token"]

print("Successfully authenticated with Dryad.")
```

The access token is temporary, so a new one should be requested when it expires.

### 5. Retrieve and download the dataset

Use the Dryad API to retrieve the dataset metadata and its associated files.

The API workflow is:

1. Request the dataset metadata using its DOI.
2. Retrieve the dataset's file listing.
3. Identify files ending in `.h5ad`.
4. Download those files using their authenticated download links.
5. Store the files in the project's `data/dryad/` directory.

The download script should use the OAuth access token in the HTTP authorization header:

```python
headers = {
    "Authorization": f"Bearer {access_token}"
}
```
You can use the script in ### `scripts/data_loader.py`.

**Note:** The exact API pagination and file-download link fields should be taken from the API response for the dataset. The download script should check HTTP response status codes and preserve the original filenames.

### 6. Verify the downloaded data

After downloading, check the contents:

```bash
find data/dryad -type f -name "*.h5ad"
```

Check the total size:

```bash
du -sh data/dryad/
```

You should obtain 2 files: adata.h5ad and adata_day35.h5ad.

### 7. Transfer the data to a local computer (optional)

To copy the downloaded data from the HPC cluster to your local computer, run the following command from your local terminal:

```bash
scp -r username@izar.hpc.epfl.ch:"path_to_data" "path_to_data_locally"
```

### Notes on reproducibility and security

- The dataset is identified by its DOI, which should remain in the project documentation.
- API credentials and access tokens must never be committed to version control.
- The download script should be kept in the repository so that the procedure can be repeated.
- Downloaded `.h5ad` files should be stored under `data/dryad/`.
- The original data should not be modified during the download process.
