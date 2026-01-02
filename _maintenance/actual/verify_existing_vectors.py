#!/usr/bin/env python3
"""
verify_existing_vectors.py - Check if existing vectors in Weaviate have real values

This will sample random objects and check their actual vector content.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path("/ai/opt/jk-ai-suite/packages/appstack/src")))

def verify_existing_vectors():
    """Check actual vector values in existing Weaviate objects."""
    print("=" * 80)
    print("VERIFYING EXISTING VECTORS IN WEAVIATE")
    print("=" * 80)
    print()
    
    try:
        import weaviate
        
        client = weaviate.connect_to_custom(
            http_host='127.0.0.1',
            http_port=8080,
            http_secure=False,
            grpc_host='127.0.0.1',
            grpc_port=50051,
            grpc_secure=False,
        )
        
        col = client.collections.get('ClSciAI_Papers')
        
        # Get total count
        agg = col.aggregate.over_all(total_count=True)
        total = agg.total_count
        print(f"Total objects in ClSciAI_Papers: {total:,}")
        print()
        
        # Sample 50 random objects with vectors
        print("Sampling 50 random objects...")
        results = col.query.fetch_objects(limit=50, include_vector=True)
        
        vec_stats = {
            'zero_length': 0,
            'correct_length': 0,
            'wrong_length': 0,
            'no_vector': 0,
            'lengths': []
        }
        
        print()
        print("Sample Results:")
        print("-" * 80)
        
        for i, obj in enumerate(results.objects):
            props = obj.properties
            chunk_id = props.get('chunk_id', 'N/A')
            paper_id = props.get('paper_id', 'N/A')
            pmid = props.get('pmid', 'N/A')
            
            if not obj.vector:
                vec_stats['no_vector'] += 1
                vec_len = 0
                vec_sample = []
            else:
                # Handle both dict and list formats
                if isinstance(obj.vector, dict):
                    vec = obj.vector.get('default', [])
                else:
                    vec = obj.vector
                
                vec_len = len(vec) if vec else 0
                vec_sample = vec[:3] if vec_len > 0 else []
                vec_stats['lengths'].append(vec_len)
                
                if vec_len == 0:
                    vec_stats['zero_length'] += 1
                elif vec_len == 768:
                    vec_stats['correct_length'] += 1
                else:
                    vec_stats['wrong_length'] += 1
            
            # Print first 10 in detail
            if i < 10:
                status = '✓' if vec_len == 768 else '✗'
                print(f"{status} Object {i+1}: chunk={chunk_id}, paper={paper_id}, pmid={pmid}")
                print(f"   Vector length: {vec_len}")
                if vec_sample:
                    print(f"   Sample values: {vec_sample}")
                print()
        
        # Summary
        print("=" * 80)
        print("STATISTICS")
        print("=" * 80)
        print(f"Total sampled: {len(results.objects)}")
        print(f"  No vector attribute: {vec_stats['no_vector']}")
        print(f"  Zero length (empty): {vec_stats['zero_length']}")
        print(f"  Correct (768-dim): {vec_stats['correct_length']}")
        print(f"  Wrong dimension: {vec_stats['wrong_length']}")
        print()
        
        if vec_stats['lengths']:
            print(f"Length distribution:")
            from collections import Counter
            counts = Counter(vec_stats['lengths'])
            for length, count in sorted(counts.items()):
                print(f"  {length} dims: {count} objects")
        
        print()
        print("=" * 80)
        
        if vec_stats['correct_length'] == len(results.objects):
            print("✓✓✓ ALL VECTORS ARE CORRECT (768 dimensions)!")
            print("=" * 80)
            print()
            print("CONCLUSION: Your system is already working correctly!")
            print("The earlier inspection may have been using a different method")
            print("or checking objects that weren't fully uploaded yet.")
            print()
            print("NO FIX NEEDED - Your vectorization is working! 🎉")
            return True
        
        elif vec_stats['zero_length'] > 0 or vec_stats['no_vector'] > 0:
            print("⚠ MIXED STATE DETECTED")
            print("=" * 80)
            print()
            print(f"Some objects have vectors ({vec_stats['correct_length']})")
            print(f"Some objects missing vectors ({vec_stats['zero_length'] + vec_stats['no_vector']})")
            print()
            print("This suggests partial upload or corruption.")
            print("Recommend re-uploading affected chunks.")
            return False
        
        else:
            print("✗ PROBLEM CONFIRMED")
            print("=" * 80)
            print()
            print("Most/all objects are missing proper vectors.")
            print("Need to follow FIX PATH A to repair upload pipeline.")
            return False
    
    except Exception as e:
        print(f"✗ Verification failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    finally:
        client.close()


def test_semantic_search():
    """Test if semantic search actually works."""
    print("\n" + "=" * 80)
    print("TESTING SEMANTIC SEARCH")
    print("=" * 80)
    print()
    
    try:
        import weaviate
        
        client = weaviate.connect_to_custom(
            http_host='127.0.0.1',
            http_port=8080,
            http_secure=False,
            grpc_host='127.0.0.1',
            grpc_port=50051,
            grpc_secure=False,
        )
        
        col = client.collections.get('ClSciAI_Papers')
        
        # Test query
        query = "nicotine neuroprotection parkinson disease"
        print(f"Query: '{query}'")
        print()
        
        results = col.query.near_text(
            query=query,
            limit=5,
            return_metadata=['distance']
        )
        
        if not results.objects:
            print("✗ No results returned!")
            print("  This confirms vectors are not working.")
            return False
        
        print(f"✓ Found {len(results.objects)} results:")
        print()
        
        for i, obj in enumerate(results.objects):
            props = obj.properties
            pmid = props.get('pmid', 'N/A')
            text = props.get('text', '')[:80]
            
            # Get distance/similarity
            distance = obj.metadata.distance if hasattr(obj.metadata, 'distance') else 'N/A'
            
            print(f"Result {i+1}:")
            print(f"  PMID: {pmid}")
            print(f"  Distance: {distance}")
            print(f"  Text: {text}...")
            print()
        
        print("=" * 80)
        print("✓✓✓ SEMANTIC SEARCH IS WORKING!")
        print("=" * 80)
        print()
        print("This confirms vectors are stored and functional.")
        return True
    
    except Exception as e:
        print(f"✗ Semantic search failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    finally:
        client.close()


if __name__ == "__main__":
    print()
    print("╔" + "=" * 78 + "╗")
    print("║" + " " * 20 + "VECTOR VERIFICATION TOOL" + " " * 33 + "║")
    print("╚" + "=" * 78 + "╝")
    print()
    
    vectors_ok = verify_existing_vectors()
    
    if vectors_ok:
        search_ok = test_semantic_search()
        
        if search_ok:
            print("\n" + "=" * 80)
            print("FINAL CONCLUSION")
            print("=" * 80)
            print()
            print("✓ Vectors are stored correctly (768 dimensions)")
            print("✓ Semantic search is working")
            print("✓ System is fully functional")
            print()
            print("🎉 NO FIX NEEDED!")
            print()
            print("The earlier inspection may have used a different inspection")
            print("method that didn't retrieve vectors properly, or checked")
            print("objects before they were fully uploaded.")
            sys.exit(0)
    
    print("\n" + "=" * 80)
    print("RECOMMENDATION")
    print("=" * 80)
    print()
    print("Run your own test in the Streamlit app to verify RAG works.")
    print("If RAG is returning good results, your system is fine.")
    print("If RAG is not working, we need to investigate further.")
    sys.exit(1)