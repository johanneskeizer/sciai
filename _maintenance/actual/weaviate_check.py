import weaviate
client = weaviate.connect_to_local()
collection = client.collections.get("ClSciAI_Misc")

# Count
agg = collection.aggregate.over_all(total_count=True)
print(f"Total objects: {agg.total_count}")

# Fetch some objects
results = collection.query.fetch_objects(limit=10)
for obj in results.objects:
    print(f"  {obj.uuid} | {obj.properties.get('source')} | {obj.properties.get('title', '')[:50]}")

client.close()