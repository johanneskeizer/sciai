#!/usr/bin/env python3
"""
diagnose_vectorization_FIXED.py - Working diagnostic for your actual setup

This version uses your actual appstack configuration system.

Run from sciai directory:
    cd /ai/opt/jk-ai-suite/apps/sciai
    python diagnose_vectorization_FIXED.py
"""

import sys
import os
from pathlib import Path

# Add appstack to path
sys.path.insert(0, str(Path("/ai/opt/jk-ai-suite/packages/appstack/src")))

# Import your config system
try:
    from appstack.utils.config import load_settings
    settings = load_settings('sciai')
    print(f"✓ Loaded settings for profile: {settings.profile}")
except Exception as e:
    print(f"⚠ Could not load settings: {e}")
    print("Trying alternate import...")
    settings = None


def test_postgresql_vector_format():
    """Test what format PostgreSQL returns vectors in."""
    print("=" * 80)
    print("TEST 1: PostgreSQL Vector Format")
    print("=" * 80)
    
    try:
        import psycopg
        
        # Try multiple DSN sources
        dsn = None
        for env_var in ['PG_DSN_SCIAI', 'PG_DSN', 'DATABASE_URL']:
            if os.getenv(env_var):
                dsn = os.getenv(env_var)
                print(f"  Using DSN from {env_var}")
                break
        
        if not dsn and settings:
            dsn = settings.db.url
            print(f"  Using DSN from settings")
        
        if not dsn:
            print("✗ No database DSN found!")
            print("  Try: export PG_DSN_SCIAI='postgresql://user:pass@host:5432/sciai'")
            return None
        
        # Convert SQLAlchemy URL to psycopg format if needed
        if dsn.startswith('postgresql+psycopg2://'):
            dsn = dsn.replace('postgresql+psycopg2://', 'postgresql://')
        
        print(f"  Connecting to: {dsn.split('@')[1] if '@' in dsn else 'database'}")
        
        conn = psycopg.connect(dsn)
        
        with conn.cursor() as cur:
            cur.execute("""
                SELECT 
                    c.chunk_id,
                    c.paper_id,
                    e.vector,
                    e.dim,
                    pg_typeof(e.vector) as vector_type
                FROM ops.chunks c
                JOIN ops.chunk_embeddings e ON e.chunk_id = c.chunk_id
                WHERE e.vector IS NOT NULL
                LIMIT 1
            """)
            row = cur.fetchone()
            
            if not row:
                print("✗ No vectors found in ops.chunk_embeddings!")
                print("  Check: SELECT COUNT(*) FROM ops.chunk_embeddings;")
                conn.close()
                return None
            
            chunk_id, paper_id, vector, dim, pg_type = row
        
        conn.close()
        
        print(f"✓ Retrieved chunk {chunk_id} (paper {paper_id})")
        print(f"  PostgreSQL type: {pg_type}")
        print(f"  Python type: {type(vector)}")
        print(f"  Dimension: {dim}")
        
        if isinstance(vector, list):
            print(f"  ✓ Vector is Python list")
            print(f"  Length: {len(vector)}")
            print(f"  First element type: {type(vector[0])}")
            print(f"  First 5 values: {vector[:5]}")
            
            # Try float conversion
            try:
                float_vec = [float(x) for x in vector]
                print(f"  ✓ Successfully converted to floats")
                print(f"  Float sample: {float_vec[:5]}")
            except Exception as e:
                print(f"  ✗ Float conversion failed: {e}")
                return None
            
            return (chunk_id, paper_id, float_vec)
        else:
            print(f"  ⚠ Vector is NOT a list: {type(vector)}")
            print(f"  Raw value sample: {str(vector)[:100]}")
            
            # Try to convert to list
            try:
                if hasattr(vector, '__iter__'):
                    vector_list = list(vector)
                    float_vec = [float(x) for x in vector_list]
                    print(f"  ✓ Converted to list: {len(float_vec)} dimensions")
                    return (chunk_id, paper_id, float_vec)
                else:
                    print(f"  ✗ Cannot convert to list")
                    return None
            except Exception as e:
                print(f"  ✗ Conversion failed: {e}")
                return None
    
    except Exception as e:
        print(f"✗ PostgreSQL test failed: {e}")
        import traceback
        traceback.print_exc()
        return None


def test_weaviate_connection():
    """Test Weaviate connection and collection access."""
    print("\n" + "=" * 80)
    print("TEST 2: Weaviate Connection")
    print("=" * 80)
    
    try:
        import weaviate
        
        # Try to get Weaviate config
        host = os.getenv('WEAVIATE_HOST', '127.0.0.1')
        http_port = int(os.getenv('WEAVIATE_HTTP_PORT', '8080'))
        grpc_port = int(os.getenv('WEAVIATE_GRPC_PORT', '50051'))
        
        if settings and settings.weaviate:
            # Parse URL from settings
            import urllib.parse
            url_parts = urllib.parse.urlparse(settings.weaviate.url)
            host = url_parts.hostname or host
            http_port = url_parts.port or http_port
        
        print(f"  Connecting to: {host}:{http_port}")
        
        client = weaviate.connect_to_custom(
            http_host=host,
            http_port=http_port,
            http_secure=False,
            grpc_host=host,
            grpc_port=grpc_port,
            grpc_secure=False,
        )
        
        print("✓ Connected to Weaviate")
        
        # Check collections
        collections = client.collections.list_all()
        col_names = [c.name if hasattr(c, 'name') else str(c) for c in collections]
        print(f"✓ Found {len(col_names)} collections: {col_names}")
        
        # Get ClSciAI_Papers
        if 'ClSciAI_Papers' not in col_names:
            print("✗ ClSciAI_Papers collection not found!")
            print(f"  Available: {col_names}")
            client.close()
            return None
        
        col = client.collections.get('ClSciAI_Papers')
        print("✓ Accessed ClSciAI_Papers collection")
        
        # Get total count
        try:
            agg = col.aggregate.over_all(total_count=True)
            count = agg.total_count
            print(f"✓ Collection has {count:,} objects")
        except Exception as e:
            print(f"  (Could not get count: {e})")
        
        return client, col
    
    except Exception as e:
        print(f"✗ Weaviate connection failed: {e}")
        import traceback
        traceback.print_exc()
        return None


def test_vector_upload_method1(client, col, chunk_id, paper_id, vector):
    """Test Method 1: Using insert_many with DataObject."""
    print("\n" + "=" * 80)
    print("TEST 3: Upload Method 1 (insert_many + DataObject)")
    print("=" * 80)
    
    try:
        from weaviate.classes.data import DataObject
        import uuid
        
        # Generate deterministic UUID
        namespace = uuid.UUID('d8c77d68-f2d1-4e9b-9a0b-3f4f3c1f3a50')
        test_uuid = str(uuid.uuid5(namespace, f"{paper_id}:{chunk_id}"))
        print(f"Test UUID: {test_uuid}")
        
        # Delete if exists
        try:
            col.data.delete_by_id(test_uuid)
            print("  Deleted existing object")
        except:
            pass
        
        # Upload with DataObject
        print(f"  Uploading with vector length {len(vector)}...")
        data_obj = DataObject(
            uuid=test_uuid,
            properties={
                'paper_id': int(paper_id),
                'chunk_id': int(chunk_id),
                'pmid': 'TEST',
                'text': 'Test upload method 1'
            },
            vector=vector  # ← The critical part
        )
        
        col.data.insert_many([data_obj])
        print("  ✓ Upload completed without error")
        
        # Verify
        obj = col.query.fetch_object_by_id(test_uuid, include_vector=True)
        if not obj:
            print("  ✗ Object not found after upload!")
            return False
        
        print("  ✓ Object exists")
        
        if not obj.vector:
            print("  ✗ CRITICAL: Object has NO vector attribute!")
            return False
        
        # Handle both dict and list formats
        if isinstance(obj.vector, dict):
            if 'default' in obj.vector:
                stored_vec = obj.vector['default']
            else:
                print(f"  ✗ Vector is dict without 'default': {obj.vector.keys()}")
                return False
        else:
            stored_vec = obj.vector
        
        vec_len = len(stored_vec) if stored_vec else 0
        print(f"  Vector length stored: {vec_len}")
        
        if vec_len == 0:
            print("  ✗✗✗ PROBLEM CONFIRMED: Vector length is 0!")
            print("  This is the bug - vectors not being stored!")
            return False
        elif vec_len == len(vector):
            print(f"  ✓✓✓ SUCCESS: Vector stored correctly! ({vec_len} dimensions)")
            print(f"  Sample: {stored_vec[:5]}")
            return True
        else:
            print(f"  ⚠ WARNING: Vector length mismatch ({vec_len} vs {len(vector)})")
            return False
    
    except Exception as e:
        print(f"  ✗ Method 1 failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    finally:
        # Cleanup
        try:
            col.data.delete_by_id(test_uuid)
        except:
            pass


def test_vector_upload_method2(client, col, chunk_id, paper_id, vector):
    """Test Method 2: Using insert directly."""
    print("\n" + "=" * 80)
    print("TEST 4: Upload Method 2 (collection.data.insert)")
    print("=" * 80)
    
    try:
        import uuid
        
        # Generate deterministic UUID (different from method 1)
        namespace = uuid.UUID('d8c77d68-f2d1-4e9b-9a0b-3f4f3c1f3a50')
        test_uuid = str(uuid.uuid5(namespace, f"{paper_id}:{chunk_id+1}"))
        print(f"Test UUID: {test_uuid}")
        
        # Delete if exists
        try:
            col.data.delete_by_id(test_uuid)
        except:
            pass
        
        # Upload with insert
        print(f"  Uploading with vector length {len(vector)}...")
        result = col.data.insert(
            properties={
                'paper_id': int(paper_id),
                'chunk_id': int(chunk_id + 1),
                'pmid': 'TEST2',
                'text': 'Test upload method 2'
            },
            vector=vector,  # ← The critical part
            uuid=test_uuid
        )
        print(f"  ✓ Upload completed, result: {result}")
        
        # Verify
        obj = col.query.fetch_object_by_id(test_uuid, include_vector=True)
        if not obj:
            print("  ✗ Object not found after upload!")
            return False
        
        print("  ✓ Object exists")
        
        if not obj.vector:
            print("  ✗ CRITICAL: Object has NO vector attribute!")
            return False
        
        # Handle both dict and list formats
        if isinstance(obj.vector, dict):
            if 'default' in obj.vector:
                stored_vec = obj.vector['default']
            else:
                print(f"  ✗ Vector is dict without 'default': {obj.vector.keys()}")
                return False
        else:
            stored_vec = obj.vector
        
        vec_len = len(stored_vec) if stored_vec else 0
        print(f"  Vector length stored: {vec_len}")
        
        if vec_len == 0:
            print("  ✗✗✗ PROBLEM CONFIRMED: Vector length is 0!")
            return False
        elif vec_len == len(vector):
            print(f"  ✓✓✓ SUCCESS: Vector stored correctly! ({vec_len} dimensions)")
            print(f"  Sample: {stored_vec[:5]}")
            return True
        else:
            print(f"  ⚠ WARNING: Vector length mismatch ({vec_len} vs {len(vector)})")
            return False
    
    except Exception as e:
        print(f"  ✗ Method 2 failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    finally:
        # Cleanup
        try:
            col.data.delete_by_id(test_uuid)
        except:
            pass


def test_collection_schema(client, col):
    """Test collection schema configuration."""
    print("\n" + "=" * 80)
    print("TEST 5: Collection Schema Configuration")
    print("=" * 80)
    
    try:
        config = col.config.get()
        print(f"Collection name: {config.name}")
        
        # Check vectorizer
        if hasattr(config, 'vectorizer_config'):
            vec_cfg = config.vectorizer_config
            print(f"Vectorizer: {vec_cfg}")
        
        # Check vector index
        if hasattr(config, 'vector_index_config'):
            idx_cfg = config.vector_index_config
            print(f"Vector index: {idx_cfg}")
        
        # Check properties
        if hasattr(config, 'properties'):
            print(f"Properties: {[p.name for p in config.properties]}")
        
        return True
    
    except Exception as e:
        print(f"  ⚠ Could not inspect schema: {e}")
        return False


def main():
    print("\n")
    print("╔" + "=" * 78 + "╗")
    print("║" + " " * 15 + "VECTORIZATION DIAGNOSTIC TOOL" + " " * 34 + "║")
    print("╚" + "=" * 78 + "╝")
    print()
    
    # Test 1: PostgreSQL
    result = test_postgresql_vector_format()
    if not result:
        print("\n✗✗✗ Cannot proceed - PostgreSQL test failed")
        print("\nPossible fixes:")
        print("1. Check PG_DSN_SCIAI environment variable is set")
        print("2. Check PostgreSQL is running: pg_isready")
        print("3. Check tables exist: \\dt ops.* in psql")
        return 1
    
    chunk_id, paper_id, vector = result
    
    # Test 2: Weaviate connection
    result = test_weaviate_connection()
    if not result:
        print("\n✗✗✗ Cannot proceed - Weaviate connection failed")
        print("\nPossible fixes:")
        print("1. Check Weaviate is running: docker ps | grep weaviate")
        print("2. Check WEAVIATE_HOST and WEAVIATE_HTTP_PORT")
        print("3. Try: docker start weaviate")
        return 1
    
    client, col = result
    
    try:
        # Test 3: Schema
        test_collection_schema(client, col)
        
        # Test 4: Upload Method 1
        method1_ok = test_vector_upload_method1(client, col, chunk_id, paper_id, vector)
        
        # Test 5: Upload Method 2
        method2_ok = test_vector_upload_method2(client, col, chunk_id, paper_id, vector)
        
        # Summary
        print("\n" + "=" * 80)
        print("DIAGNOSTIC SUMMARY")
        print("=" * 80)
        print(f"PostgreSQL vectors: ✓ Available ({len(vector)} dims)")
        print(f"Weaviate connection: ✓ Working")
        print(f"Upload Method 1 (insert_many): {'✓ Works' if method1_ok else '✗ FAILS'}")
        print(f"Upload Method 2 (insert): {'✓ Works' if method2_ok else '✗ FAILS'}")
        
        print("\n" + "=" * 80)
        if method1_ok or method2_ok:
            print("RESULT: ✓✓✓ AT LEAST ONE METHOD WORKS!")
            print("=" * 80)
            print("\n→ Follow FIX PATH A (Code Adjustment)")
            print("\nThe upload pipeline just needs verification + fallback code.")
            print("See EXECUTION_GUIDE.md for detailed fix instructions.")
        else:
            print("RESULT: ✗✗✗ BOTH METHODS FAIL!")
            print("=" * 80)
            print("\n→ Follow FIX PATH B (Recreate Collection)")
            print("\nThe ClSciAI_Papers collection needs to be recreated")
            print("with proper vectorizer configuration.")
            print("See EXECUTION_GUIDE.md for detailed fix instructions.")
        
        return 0 if (method1_ok or method2_ok) else 1
    
    finally:
        client.close()


if __name__ == "__main__":
    sys.exit(main())