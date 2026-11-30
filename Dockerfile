FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-devel

# Install NNUNETV2 and OpenVINO (used for CPU inference)
RUN apt update && apt install -y git
RUN pip install nnunetv2==2.8.1 gdown openvino==2026.3.1
RUN pip install --upgrade git+https://github.com/FabianIsensee/hiddenlayer.git
RUN mkdir /input /output /assets

# Prepare folders for NNUNETV2
WORKDIR /output
ENV nnUNet_results=/assets
ENV nnUNet_raw=/assets
ENV nnUNet_preprocessed=/assets
ENV nnUNet_compile=false

# Download and install pretrained model
ENV MODEL_URL=https://drive.google.com/file/d/1SvGhxReZe3SbaGfiOrmvjmoVqMxibyW0/view?usp=sharing
RUN gdown ${MODEL_URL} -O /assets/nnUNetv2_pretrained_model.zip && \
    nnUNetv2_install_pretrained_model_from_zip /assets/nnUNetv2_pretrained_model.zip && \
    rm /assets/nnUNetv2_pretrained_model.zip

# Convert the 3d_fullres folds to OpenVINO IR for CPU inference
COPY assets/nnunet_openvino.py /assets
ENV OPENVINO_RUNTIME_DIR=/assets/openvino_3d_fullres
RUN python3 /assets/nnunet_openvino.py convert \
    --model-dir /assets/Dataset003_WinMultiICHv4/nnUNetTrainer__nnUNetPlans__3d_fullres \
    --runtime-dir ${OPENVINO_RUNTIME_DIR} \
    --folds 0 1 2 3 4

COPY assets/inference.sh /assets
COPY assets/preprocess.py /assets
COPY assets/avnir_iips_banner.py /assets

ENTRYPOINT [ "bash", "/assets/inference.sh" ]
