import os
if os.environ.get('PROPS_SHARED_READ_RETRY') == '1':
    from storage_retry import install
    install()
