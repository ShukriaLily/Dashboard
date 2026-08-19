#!/usr/bin/env node
import "source-map-support/register";
import * as cdk from "aws-cdk-lib";
import { DashboardStack } from "../lib/stack";

const app = new cdk.App();

const imageTag = app.node.tryGetContext("imageTag") || "latest";

new DashboardStack(app, "PredictiveAssetMaintenanceStack", {
  env: {
    account: "700587405264",
    region: "us-east-1",
  },
  imageTag,
  tags: {
    Project: "PredictiveAssetMaintenance",
    Spec: "bedrock-dashboard-iac",
    ManagedBy: "aws-cdk",
    CostCenter: "DelDOT-VIP",
  },
});

app.synth();
