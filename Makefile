CLUSTER_NAME ?= responsible-credit-ai
NAMESPACE ?= responsible-credit-ai
RELEASE_NAME ?= responsible-credit-ai
API_IMAGE ?= responsible-credit-ai-api
DASHBOARD_IMAGE ?= responsible-credit-ai-dashboard
IMAGE_TAG ?= local
CHART ?= charts/responsible-credit-ai
API_URL ?= http://api.127.0.0.1.nip.io:8080
DASHBOARD_URL ?= http://dashboard.127.0.0.1.nip.io:8080

.PHONY: cluster build load-images infra deploy wait smoke-test load-test helm-lint render destroy

cluster:
	kind get clusters | grep -qx "$(CLUSTER_NAME)" || kind create cluster --name "$(CLUSTER_NAME)" --config k8s/kind/cluster.yaml

build:
	docker build -f Dockerfile.api -t $(API_IMAGE):$(IMAGE_TAG) .
	docker build -f Dockerfile.dashboard -t $(DASHBOARD_IMAGE):$(IMAGE_TAG) .

load-images:
	kind load docker-image $(API_IMAGE):$(IMAGE_TAG) --name "$(CLUSTER_NAME)"
	kind load docker-image $(DASHBOARD_IMAGE):$(IMAGE_TAG) --name "$(CLUSTER_NAME)"

infra:
	kubectl apply -f https://github.com/kubernetes-sigs/gateway-api/releases/download/v1.4.0/standard-install.yaml
	helm repo add traefik https://traefik.github.io/charts || true
	helm repo add metrics-server https://kubernetes-sigs.github.io/metrics-server/ || true
	helm repo add prometheus-community https://prometheus-community.github.io/helm-charts || true
	helm repo update
	helm upgrade --install traefik traefik/traefik --namespace traefik --create-namespace --values k8s/traefik/values.yaml
	helm upgrade --install metrics-server metrics-server/metrics-server --namespace kube-system --values k8s/metrics-server/values.yaml
	helm upgrade --install monitoring prometheus-community/kube-prometheus-stack --namespace monitoring --create-namespace --values k8s/monitoring/values.yaml

deploy: cluster build load-images infra
	helm upgrade --install "$(RELEASE_NAME)" "$(CHART)" --namespace "$(NAMESPACE)" --create-namespace \
		--set api.image.repository=$(API_IMAGE) \
		--set api.image.tag=$(IMAGE_TAG) \
		--set dashboard.image.repository=$(DASHBOARD_IMAGE) \
		--set dashboard.image.tag=$(IMAGE_TAG)
	$(MAKE) wait

wait:
	kubectl wait --for=condition=available deployment/$(RELEASE_NAME)-api -n "$(NAMESPACE)" --timeout=300s
	kubectl wait --for=condition=available deployment/$(RELEASE_NAME)-dashboard -n "$(NAMESPACE)" --timeout=300s
	kubectl wait --for=condition=complete job/$(RELEASE_NAME)-train -n "$(NAMESPACE)" --timeout=600s

smoke-test:
	API_URL="$(API_URL)" DASHBOARD_URL="$(DASHBOARD_URL)" sh scripts/k8s/smoke-test.sh

load-test:
	API_URL="$(API_URL)" NAMESPACE="$(NAMESPACE)" sh scripts/k8s/load-test.sh

helm-lint:
	helm lint "$(CHART)"

render:
	helm template "$(RELEASE_NAME)" "$(CHART)" --namespace "$(NAMESPACE)" > rendered.yaml

destroy:
	kind delete cluster --name "$(CLUSTER_NAME)"
