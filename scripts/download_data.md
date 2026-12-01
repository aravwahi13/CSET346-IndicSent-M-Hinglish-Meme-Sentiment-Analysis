# Download Memotion 3 data

The official GitHub repository at `https://github.com/Shreyashm16/Memotion-3.0` currently contains project information and a notebook but not the labelled images and CSV files required by this project.

Download the dataset only from the task organisers or another authorised source. Check the source terms before use. Place the archive outside version control, for example:

```text
data/raw/memotion/images/
data/raw/memotion/labels.csv
```

The loader accepts a labelled CSV with these columns:

```text
image_path,text,label
```

Run the data phase with:

```bash
python -m src.data --csv data/raw/memotion/labels.csv --image_root data/raw/memotion/images
```
