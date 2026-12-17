# Deploying EchoCache on AWS (step by step)

Everything below runs in **AWS CloudShell** (console top bar `>_`, region **us-east-1**). CloudShell keeps your
home folder between sessions and already has the AWS CLI, Python 3 and boto3, using your login's permissions.

## 0. One-time account setup (console)
1. Create the account (Free plan), enable **MFA** on the root user, create a **budget** (Billing → Budgets → $20).
2. Check the EC2 vCPU quota (need ≥ 6 for worker + 2 API instances):
   ```bash
   aws service-quotas get-service-quota --service-code ec2 --quota-code L-1216C47A --query Quota.Value
   ```
3. Store the Hugging Face token (LMSYS is gated) as an encrypted parameter — the worker reads it via its role:
   ```bash
   read -s -p "HF token: " T && aws ssm put-parameter --name /echocache/hf_token --type SecureString --value "$T" --overwrite && unset T
   ```

## 1. Deploy the stack (~10 min)
```bash
git clone https://github.com/muhammadhany222/echocache.git && cd echocache
aws cloudformation deploy --stack-name echocache \
  --template-file infra/aws/echocache-stack.yaml --capabilities CAPABILITY_NAMED_IAM
aws cloudformation describe-stacks --stack-name echocache --query "Stacks[0].Outputs" --output table
```
Instances then bootstrap for ~10–15 min (pip install, Ollama + model). Progress:
CloudWatch → Log groups → `/echocache/worker` and `/echocache/api` → stream `…/bootstrap`.

## 2. One IAM user per member (rubric B4)
Each member gets their own console login in the `echocache-team` group (read-only + start/stop project instances +
Session Manager + project bucket). Passwords are generated, printed once, and must be changed at first login:
```bash
for u in mohamed david youssef shahd; do
  P="Ec-$(openssl rand -hex 6)!A1"
  aws iam create-user --user-name $u >/dev/null
  aws iam add-user-to-group --user-name $u --group-name echocache-team
  aws iam create-login-profile --user-name $u --password "$P" --password-reset-required >/dev/null
  echo "$u  $P"
done
echo "Sign-in URL: https://$(aws sts get-caller-identity --query Account --output text).signin.aws.amazon.com/console"
```
Send each member their line privately. Use the `mohamed` user (not root) for daily work.

## 3. Run the experiments on the worker EC2 (rubric B2)
Open a shell on the worker **without SSH** (Session Manager):
```bash
W=$(aws cloudformation describe-stacks --stack-name echocache --query "Stacks[0].Outputs[?OutputKey=='WorkerInstanceId'].OutputValue" --output text)
aws ssm start-session --target $W          # or EC2 console → instance → Connect → Session Manager
```
Inside the session:
```bash
sudo -iu ubuntu
cat /var/log/echocache/bootstrap-done.log          # must say BOOTSTRAP DONE
cd /opt/echocache/repo && git pull
nohup bash infra/aws/run_all.sh all >/dev/null 2>&1 &
tail -f /var/log/echocache/*.log                    # also visible in CloudWatch Logs /echocache/worker
```
Total ≈ 6–8 h on 2 vCPUs. Stages can also be run one by one: `bash infra/aws/run_all.sh qqp` (see run_all.sh).
The worker stops itself after 2 h idle (CloudWatch alarm `echocache-worker-idle-stop`).

## 4. Demo + Auto Scaling test (rubric B6, D2)
- Demo UI: open the `LoadBalancerUrl` output in a browser (served by the Auto Scaling group through the ALB).
- Scaling: in CloudShell
  ```bash
  python3 infra/aws/scale_test.py "$(aws cloudformation describe-stacks --stack-name echocache --query "Stacks[0].Outputs[?OutputKey=='ApiUrl'].OutputValue" --output text)" \
     --minutes 30 --concurrency 6 --bucket echocache-$(aws sts get-caller-identity --query Account --output text)-us-east-1
  ```
  Watch CloudWatch → Dashboards → `echocache`: CPU rises above 50 %, desired capacity goes 1 → 2, a second
  instance in the other AZ becomes InService. Screenshot this.

## 5. Evidence to screenshot
CloudFormation stack (resources tab) · VPC resource map · EC2 instances (type, AMI, key pair "none – SSM", EBS) ·
S3 bucket (Block Public Access, versioning, folders) · IAM role + users · security groups · ALB + target groups ·
ASG activity history · CloudWatch dashboard, log groups, alarms · Lambda + its logs · Billing.

## 6. Cost control and clean-up
Running cost ≈ $0.10/h per EC2 + $0.045/h NAT gateway + ~$0.02/h ALB. When idle:
```bash
aws ec2 stop-instances --instance-ids $W
aws autoscaling update-auto-scaling-group --auto-scaling-group-name echocache-asg --min-size 0 --desired-capacity 0
```
After grading: `aws cloudformation delete-stack --stack-name echocache` (the S3 bucket is retained; empty it, then delete).
