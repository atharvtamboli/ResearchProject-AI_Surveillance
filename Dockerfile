FROM nvcr.io/nvidia/deepstream:7.0-triton-multiarch

# Upgrade pip and install cuda-python
RUN pip3 install --no-cache-dir --upgrade pip &&     pip3 install --no-cache-dir cuda-python

# Copy the local pyds wheel and install it permanently
COPY pyds-1.1.11-py3-none-linux_x86_64.whl /tmp/
RUN pip3 install --no-cache-dir /tmp/pyds-1.1.11-py3-none-linux_x86_64.whl &&     rm /tmp/pyds-1.1.11-py3-none-linux_x86_64.whl

COPY requirements.txt /tmp/factorycv-requirements.txt
RUN python3 -m pip install --no-cache-dir --target /opt/factorycv-python -r /tmp/factorycv-requirements.txt
ENV PYTHONPATH=/opt/factorycv-python:${PYTHONPATH}

WORKDIR /workspace/FactoryCV
