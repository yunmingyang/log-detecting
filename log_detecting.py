import argparse
import json
import re
import requests

from utils.db_adapter import DBAdapter


def extract_error(log):
    pattern = r"Traceback \(most recent call last\):.*?\nwait_js_cond[^\n]*"
    match = re.search(pattern, log, re.DOTALL)

    if match:
        return match.group(0)
    return None


parser = argparse.ArgumentParser()
parser .add_argument("result_path", help="the json file which is the processed log of cockpit-machines")
args = parser.parse_args()

with open("./conf/setting.json", 'r', encoding='utf-8') as f:
    conf = json.load(f)
db_host = conf['db_host']
db_port = conf['db_port']
ollama_url = conf['ollama_url']
embedding_model = conf['embedding_model']
ollama_url_embedding = ollama_url + "/api/embed"
data = { "model": embedding_model }

db_ada = DBAdapter(db_host, db_port)
client = db_ada.get_client()
collection = db_ada.get_collection(conf['collection_name'])
print(f"get client - {client}, get collection - {collection}")

with open(args.result_path, 'r', encoding='utf-8') as f:
    input_result = json.load(f)

for i in input_result:
    print(i['caseFullRes'], ' --- ', i['result'])
    if i['result'] == 'failed':
        error_message = extract_error(i['log'])
        print(f"get error message - {error_message}")

        data["input"] = error_message
        err_embedding = requests.post(ollama_url_embedding,
                                      data=json.dumps(data)).json()['embeddings'][0]
        print(f"get err_embedding - {err_embedding}")

        res = collection.query(query_embeddings=[err_embedding])
        print(f"query result - {res}.\n---\nDistance - {res['distances']}\nReason: {res['metadatas'][0][0]['reason']}")
        i['suggestion'] = res['metadatas'][0][0]['reason']

with open(args.result_path, 'w', encoding='utf-8') as f:
    json.dump(input_result, f, indent=4, ensure_ascii=False)
