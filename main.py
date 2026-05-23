from vespa.package import(
    ApplicationPackage, 
    Field,
    Schema,
    Document,
    RankProfile,
    FieldSet,
    Function,
)
import docker
from vespa.deployment import VespaDocker
from vespa.io import VespaResponse
from datasets import load_dataset
from tqdm import tqdm


package = ApplicationPackage(
    name="simplesearch",
    schema=[
        Schema(
            name="doc",
            document=Document(
                fields=[
                    Field(
                        name="id", type="string", indexing=["summary"], required=True
                    ),
                    Field(
                        name="text",
                        type="string",
                        indexing=["index", "summary"],
                        required=True,
                        index="enable-bm25",
                    ),
                    Field(
                        name="url",
                        type="string",
                        indexing=["index","summary"],
                        required=True,
                    ),
                ]
            ),
            fieldsets=[
                FieldSet(name="default", fields=["text","url"]),
            ],
            rank_profiles=[
                RankProfile(
                    name="bm25",
                    functions=[
                        Function(
                            name="bm25texturl",
                            expression="bm25(text) + 0.1 * bm25(url)"
                        )
                    ],
                    first_phase="bm25texturl"
                )
            ]
        ),
    ],
)


client = docker.from_env()
try:
    existing = client.containers.get("simplesearch")
    existing.remove(force=True)
except docker.errors.NotFound:
    pass

container = client.containers.run(
    "vespaengine/vespa",
    detach=True,
    name="simplesearch",
    hostname="simplesearch",
    privileged=True,
    environment={"VESPA_HOSTNAME": "simplesearch"},
    ports={8080: 8080, 19071: 19071},
)

vespa_docker = VespaDocker(port=8080, container=container)
app = vespa_docker.deploy(application_package=package)


# Load the dataset
NUM_DOCS = 1000
dataset = load_dataset("HuggingFaceFW/fineweb", "CC-MAIN-2025-26", split="train", streaming=True)
vespa_feed = dataset.take(NUM_DOCS)
vespa_feed = vespa_feed.map(lambda x: {
    "id": x["id"],
    "text": x["text"],
    "url": x["url"]
})

pbar = tqdm(desc="Feeding data to Vespa", unit="docs", total=NUM_DOCS)
feed_count = {"success": 0, "failure": 0}


def callback(response : VespaResponse, id:str):
    if response.is_successful():
        feed_count["success"] += 1
    else:
        feed_count["failure"] += 1
        pbar.write(f"Failed to feed document with id {id}. Response: {response}")
    pbar.update(1)


# Feed the data to Vespa
app.feed_iterable(vespa_feed, schema="doc", batch_size=1000, num_threads=6, callback=callback)
pbar.close()
print(f"Feed complete: {feed_count['success']} success, {feed_count['failure']} failure")