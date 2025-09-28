#!/usr/bin/env python3

import chromadb
import json
import requests


def parse_conf(location: str) -> dict:
    with open(location) as f:
        conf = json.load(f)
    return conf


def create_or_get_collection(client, name):
    try:
        return client.get_collection(name)
    except Exception:
        return client.create_collection(name,
                                        configuration={
                                            "hnsw":{
                                                "space": "cosine",
                                                "ef_construction": 200
                                            }
                                        })


def list_collecitons(client):
    collection_list = client.list_collections()
    for c in collection_list:
        print(c.name)
    return collection_list


def remove_collection(client, name):
    client.delete_collection(name)


if __name__ == '__main__':
    conf = parse_conf("./conf/setting.json")
    db_host = conf['db_host']
    db_port = conf['db_port']
    ollama_url = conf['ollama_url']
    embedding_model = conf['embedding_model']
    for k, v in conf.items():
        print(f"get - {k}, {v}")

    with open("./conf/example") as f:
        input = f.read()
    print(f"get - {input}")

    with open("./conf/reason") as f:
        reason = f.read()
    print(f"get - {reason}")

    ollama_url_embedding = ollama_url + "/api/embed"
    data = {
        "model": embedding_model,
        "input": input
    }
    input_embedding = requests.post(ollama_url_embedding,
                                    data=json.dumps(data)).json()['embeddings'][0]
    print(f"get - {input_embedding}")

    client = chromadb.HttpClient(host=db_host, port=db_port)
    collection = create_or_get_collection(client, conf['collection_name'])
    print(collection.configuration)

    # collection.upsert(
    #     ids=["test1"],
    #     documents=[input],
    #     embeddings=[input_embedding],
    #     metadatas={"reason": reason}
    # )
    # print(collection.get(ids=['test1']))

    another_input = "test"
    another_input_embedding = requests.post(ollama_url_embedding,
                                            data=json.dumps({
                                                "model": embedding_model,
                                                "input": another_input
                                            })).json()['embeddings'][0]
    print(f"get - {another_input_embedding}")

    query_res = collection.query(query_embeddings=[another_input_embedding])
    print(f"all - {query_res}")
    # cosine distance, the smaller number
    print(f"distances - {query_res['distances']}")