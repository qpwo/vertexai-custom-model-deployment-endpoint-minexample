#!/bin/bash
set -ex
source config.env

mkdir -p weights
if [ ! -f weights/model.pt ]; then
  python -c "import torch; torch.save(torch.randn(3, 912, 912), 'weights/model.pt')"
fi

docker build --platform linux/amd64 -t $IMAGE_URI .
docker push $IMAGE_URI

gcloud ai models upload --region=$REGION --project=$PROJECT_ID --display-name=$MODEL_NAME \
  --container-image-uri=$IMAGE_URI --container-health-route=/health --container-predict-route=/predict \
  --container-ports=8080

MOD=$(gcloud ai models list --region=$REGION --project=$PROJECT_ID --filter="displayName=$MODEL_NAME" --format="value(name)" | sort -r | head -1 | xargs basename)

gcloud ai endpoints create --region=$REGION --project=$PROJECT_ID --display-name=$MODEL_NAME || true
END=$(gcloud ai endpoints list --region=$REGION --project=$PROJECT_ID --filter="displayName=$MODEL_NAME" --format="value(name)" | sort -r | head -1 | xargs basename)

gcloud ai endpoints deploy-model $END --region=$REGION --project=$PROJECT_ID --model=$MOD \
  --display-name=$MODEL_NAME --machine-type=n1-standard-4 --accelerator=type=nvidia-tesla-t4,count=1 \
  --min-replica-count=1 --max-replica-count=1

echo "ENDPOINT_ID=$END" > endpoint.env
