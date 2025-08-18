# bm25_el
A library for entity linking with BM25

## Usage
### Install
```
git clone git@github.com:YuSawan/bm25_el.git
cd bm25_el
python -m  venv .venv
source .venv/bin/activate
pip install .
```

### Dataset preparation
#### Dataset
```
{
  "id": "doc-001",
  "examples": [
    {
      "id": "doc-001-P1",
      "text": "She graduated from NAIST.",
      "entities": [
        {
          "start": 19,
          "end": 24,
          "label": ["000011"],
        }
      ],
    }
  ]
}
```

#### Dictionary
```
{
  "id": "000011",
  "name": "NAIST",
  "description": "NAIST is located in Ikoma."
}
```

### Build Index
```
build_index -d ./datasets/dictionary.jsonl -o ./retriever/ -l en
```

### Evaluation
```
bm25_eval -i ./datasets/test.jsonl -d ./datasets/dictionary.jsonl \
    -o results -r ./retriever/ -l en -n 4
```

### Retrieve Candidates
```
get_candidates -i ./datasets/train.jsonl -d ./datasets/dictionary.jsonl \
    -o ./datasets_with_candidates/ -r ./retriever/ -k 10 -l en -n 4
```
