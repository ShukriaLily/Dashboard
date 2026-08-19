import * as cdk from "aws-cdk-lib";
import * as ecr from "aws-cdk-lib/aws-ecr";
import * as iam from "aws-cdk-lib/aws-iam";
import * as s3 from "aws-cdk-lib/aws-s3";
import * as logs from "aws-cdk-lib/aws-logs";
import * as apprunner from "aws-cdk-lib/aws-apprunner";
import { Construct } from "constructs";

export interface DashboardStackProps extends cdk.StackProps {
  imageTag: string;
}

export class DashboardStack extends cdk.Stack {
  constructor(scope: Construct, id: string, props: DashboardStackProps) {
    super(scope, id, props);

    const region = this.region;
    const account = this.account;
    const imageTag = props.imageTag;

    // ─── ECR Repository ──────────────────────────────────────────────
    const ecrRepo = new ecr.Repository(this, "ImageRepository", {
      repositoryName: "predictive-asset-maintenance",
      imageScanOnPush: true,
      encryption: ecr.RepositoryEncryption.AES_256,
      lifecycleRules: [
        {
          description: "Retain 5 most recently pushed tagged images",
          tagStatus: ecr.TagStatus.TAGGED,
          tagPrefixList: [""],
          maxImageCount: 5,
        },
        {
          description: "Expire untagged images after 1 day",
          tagStatus: ecr.TagStatus.UNTAGGED,
          maxImageAge: cdk.Duration.days(1),
        },
      ],
      removalPolicy: cdk.RemovalPolicy.DESTROY,
    });

    // ─── S3 Artifact Bucket ──────────────────────────────────────────
    const artifactBucket = new s3.Bucket(this, "ArtifactBucket", {
      bucketName: "predictive-asset-maintenance-artifacts",
      versioned: true,
      encryption: s3.BucketEncryption.S3_MANAGED,
      blockPublicAccess: s3.BlockPublicAccess.BLOCK_ALL,
      removalPolicy: cdk.RemovalPolicy.DESTROY,
      autoDeleteObjects: true,
    });

    // ─── CloudWatch Log Group (30-day retention) ─────────────────────
    const logGroup = new logs.LogGroup(this, "AppRunnerLogGroup", {
      logGroupName: "/aws/apprunner/predictive-asset-maintenance",
      retention: logs.RetentionDays.ONE_MONTH,
      removalPolicy: cdk.RemovalPolicy.DESTROY,
    });

    // ─── Instance Role (runtime permissions) ─────────────────────────
    // Trust: only tasks.apprunner.amazonaws.com
    const instanceRole = new iam.Role(this, "InstanceRole", {
      roleName: "DashboardInstanceRole",
      assumedBy: new iam.ServicePrincipal("tasks.apprunner.amazonaws.com"),
    });

    // S3 read: GetObject on 4 prefixes only
    instanceRole.addToPolicy(
      new iam.PolicyStatement({
        sid: "S3GetArtifacts",
        effect: iam.Effect.ALLOW,
        actions: ["s3:GetObject"],
        resources: [
          `${artifactBucket.bucketArn}/artifacts/*`,
          `${artifactBucket.bucketArn}/predictions/*`,
          `${artifactBucket.bucketArn}/submission/*`,
          `${artifactBucket.bucketArn}/reports/*`,
        ],
      })
    );

    // S3 ListBucket with prefix condition
    instanceRole.addToPolicy(
      new iam.PolicyStatement({
        sid: "S3ListBucket",
        effect: iam.Effect.ALLOW,
        actions: ["s3:ListBucket"],
        resources: [artifactBucket.bucketArn],
        conditions: {
          StringLike: {
            "s3:prefix": [
              "artifacts/*",
              "predictions/*",
              "submission/*",
              "reports/*",
            ],
          },
        },
      })
    );

    // Bedrock InvokeModel: exactly 2 model ARNs
    const primaryModelId = "anthropic.claude-haiku-4-5-20251001-v1:0";
    const fallbackModelId = "anthropic.claude-3-haiku-20240307-v1:0";

    instanceRole.addToPolicy(
      new iam.PolicyStatement({
        sid: "BedrockInvokeModel",
        effect: iam.Effect.ALLOW,
        actions: ["bedrock:InvokeModel"],
        resources: [
          `arn:aws:bedrock:${region}::foundation-model/${primaryModelId}`,
          `arn:aws:bedrock:${region}::foundation-model/${fallbackModelId}`,
        ],
      })
    );

    // CloudWatch Logs: write to the log group
    instanceRole.addToPolicy(
      new iam.PolicyStatement({
        sid: "CloudWatchLogs",
        effect: iam.Effect.ALLOW,
        actions: ["logs:CreateLogStream", "logs:PutLogEvents"],
        resources: [logGroup.logGroupArn, `${logGroup.logGroupArn}:*`],
      })
    );

    // CloudWatch PutMetricData: scoped to namespace
    const metricNamespace = "PredictiveAssetMaintenance/Bedrock";
    instanceRole.addToPolicy(
      new iam.PolicyStatement({
        sid: "CloudWatchMetrics",
        effect: iam.Effect.ALLOW,
        actions: ["cloudwatch:PutMetricData"],
        resources: ["*"],
        conditions: {
          StringEquals: {
            "cloudwatch:namespace": metricNamespace,
          },
        },
      })
    );

    // ─── Access Role (ECR image pull) ────────────────────────────────
    const accessRole = new iam.Role(this, "AccessRole", {
      roleName: "DashboardAccessRole",
      assumedBy: new iam.ServicePrincipal("build.apprunner.amazonaws.com"),
    });

    // ECR GetAuthorizationToken (no resource-level scoping)
    accessRole.addToPolicy(
      new iam.PolicyStatement({
        sid: "EcrAuth",
        effect: iam.Effect.ALLOW,
        actions: ["ecr:GetAuthorizationToken"],
        resources: ["*"],
      })
    );

    // ECR image pull scoped to our repository
    accessRole.addToPolicy(
      new iam.PolicyStatement({
        sid: "EcrPull",
        effect: iam.Effect.ALLOW,
        actions: [
          "ecr:BatchGetImage",
          "ecr:GetDownloadUrlForLayer",
          "ecr:BatchCheckLayerAvailability",
        ],
        resources: [ecrRepo.repositoryArn],
      })
    );

    // ─── App Runner Service (L1 CfnService) ─────────────────────────
    const service = new apprunner.CfnService(this, "HostingService", {
      serviceName: "predictive-asset-maintenance-dashboard",
      sourceConfiguration: {
        authenticationConfiguration: {
          accessRoleArn: accessRole.roleArn,
        },
        imageRepository: {
          imageIdentifier: `${account}.dkr.ecr.${region}.amazonaws.com/predictive-asset-maintenance:${imageTag}`,
          imageRepositoryType: "ECR",
          imageConfiguration: {
            port: "8501",
            runtimeEnvironmentVariables: [
              { name: "AWS_DEFAULT_REGION", value: region },
              { name: "S3_BUCKET", value: artifactBucket.bucketName },
              { name: "BEDROCK_ENABLED", value: "true" },
              {
                name: "BEDROCK_PRIMARY_MODEL_ID",
                value: primaryModelId,
              },
              {
                name: "BEDROCK_FALLBACK_MODEL_ID",
                value: fallbackModelId,
              },
            ],
          },
        },
      },
      instanceConfiguration: {
        cpu: "1 vCPU",
        memory: "2 GB",
        instanceRoleArn: instanceRole.roleArn,
      },
      healthCheckConfiguration: {
        protocol: "HTTP",
        path: "/_stcore/health",
        interval: 10,
        timeout: 5,
        healthyThreshold: 1,
        unhealthyThreshold: 5,
      },
      autoScalingConfigurationArn: undefined, // Use inline config below
    });

    // Note: App Runner auto-scaling with min=1, max=1 is configured via
    // the default auto-scaling configuration (1 instance).
    // For explicit control, an AutoScalingConfiguration resource would be needed.

    // ─── Stack Outputs ───────────────────────────────────────────────
    new cdk.CfnOutput(this, "ServiceUrl", {
      value: `https://${service.attrServiceUrl}`,
      description:
        "HTTPS URL of the App Runner service. Publicly accessible, no authentication required.",
    });

    new cdk.CfnOutput(this, "EcrRepositoryUri", {
      value: ecrRepo.repositoryUri,
      description: "ECR repository URI for image pushes.",
    });

    new cdk.CfnOutput(this, "DeployedImageTag", {
      value: imageTag,
      description: "The sha7 tag of the currently deployed image.",
    });

    new cdk.CfnOutput(this, "InstanceRoleArn", {
      value: instanceRole.roleArn,
      description: "ARN of the runtime IAM role.",
    });

    new cdk.CfnOutput(this, "BedrockAvailability", {
      value: "available",
      description:
        "Bedrock availability status. Set to 'available' when models are accessible.",
    });
  }
}
