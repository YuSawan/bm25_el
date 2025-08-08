import os
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any, Optional

from datasets import Dataset, load_dataset


@dataclass
class Entity:
    id: str
    name: str
    description: str
    label_id: int


@dataclass
class EntityDictionary:
    entity_dict: Dataset
    entity_ids: list[str]
    nil_id: Optional[str] = None

    def __init__(
            self,
            dictionary_path: str|os.PathLike,
            cache_dir: Optional[str] = None,
        ) -> None:
        self.entity_dict = self.read_dictionary(dictionary_path, cache_dir)
        self.entity_ids = list(self.entity_dict['id'])

    def read_dictionary(
            self,
            dictionary_path: str|os.PathLike,
            cache_dir: Optional[str] = None,
        ) -> Dataset:
        def preprocess(documents: Dataset) -> Any:
            outputs: dict[str, list[Any]] = {"id": [], "name": [], "description": []}
            for idx, name, description in zip(documents["id"], documents["name"], documents["description"]):
                try:
                    description = self.get_description(name=name, description=description)
                except KeyError:
                    description = self.get_description(name=name)
                outputs["id"].append(idx)
                outputs["name"].append(name)
                outputs["description"].append(description)
            return outputs

        raw_dictionary = load_dataset("json", data_files={"dictionary": dictionary_path}, cache_dir=cache_dir)
        column_names = next(iter(raw_dictionary.values())).column_names
        dictionary = raw_dictionary.map(preprocess, batched=True, remove_columns=column_names)["dictionary"]
        return dictionary

    def __call__(self, key: str) -> Entity:
        index = self.entity_dict["id"].index(key)
        value = self.entity_dict[index]
        return Entity(id=value["id"], name=value["name"], description=value["description"], label_id=index)

    def __len__(self) -> int:
        return len(self.entity_dict)

    def __iter__(self) -> Iterator[Entity]:
        for index, value in enumerate(self.entity_dict):
            yield Entity(id=value["id"], name=value["name"], description=value["description"], label_id=index)

    def __getitem__(self, idx: int) -> Entity:
        value = self.entity_dict[idx]
        return Entity(id=value["id"], name=value["name"], description=value["description"], label_id=idx)

    def get_description(self, name: str, description: Optional[str] = None) -> str:
        text = name + ": "
        text += description if description else f"{name} is an entity in this dictionary."
        return text
