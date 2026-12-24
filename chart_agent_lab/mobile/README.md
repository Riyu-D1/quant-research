# Chart Agent Lab v10 — iOS App (Capacitor)

Shares the exact same Vite + React frontend (`../frontend/dist`) and FastAPI paper-trading backend as the macOS Electron app.

- **Bundle ID:** `com.riyansh.chartagentlab`
- **Display Name:** `Chart Agent Lab`
- **Paper Trading ONLY:** No real broker orders.

## 1. Local Setup & Running in Xcode / Simulator

```bash
# Build shared frontend
cd ../frontend
npm ci && npm run build

# Install Capacitor & generate iOS project (first time)
cd ../mobile
npm install
npx cap add ios
npx cap sync ios
```

Open `ios/App/App/Info.plist` and add the `NSAppTransportSecurity` block from `Info.plist.patch.xml` so iOS allows HTTP connections to your Mac on local Wi-Fi (`NSAllowsLocalNetworking = true`).

Then open Xcode:
```bash
npx cap open ios
```
Select your iPhone Simulator or connected iPhone and press **Run**.

### Connecting iPhone to Your Mac on Wi-Fi
1. On your Mac app, open **Data → Allow LAN / iPhone Access (0.0.0.0)** and restart the app.
2. In Chart Agent Lab on your iPhone, tap **Menu → Server URL & iPhone Connection**.
3. Enter `http://<your-mac-lan-ip>:8765` (shown in the Mac app dialog / Settings).
4. Tap **Ping /api/health** to verify latency, then **Apply URL**.

## 2. Sideloading the Unsigned `.ipa` from CI
1. Run the GitHub Actions workflow **Build Chart Agent Lab iOS App** (`workflow_dispatch`, leave `upload_testflight` unchecked).
2. Download the artifact **`ChartAgentLab-ios-unsigned`** (`ChartAgentLab-unsigned.ipa`).
3. Sideload onto your iPhone with AltStore, Sideloadly, or Xcode signing.

## 3. TestFlight Publishing (Optional Apple Developer Secrets)
When you are ready to publish to TestFlight, add these repository secrets in GitHub (**Settings → Secrets and variables → Actions**):

| Secret Name | Description |
|---|---|
| `APPLE_CERT_P12` | Base64-encoded Apple Distribution `.p12` certificate |
| `APPLE_CERT_PASSWORD` | Password for the `.p12` certificate |
| `APPLE_PROVISIONING_PROFILE` | Base64-encoded App Store `.mobileprovision` profile |
| `ASC_API_KEY_ID` | App Store Connect API Key ID |
| `ASC_API_ISSUER_ID` | App Store Connect API Issuer ID |
| `ASC_API_KEY_P8` | App Store Connect `.p8` private key contents |

Never commit certificates, provisioning profiles, or API keys to git.
Once those secrets are set, trigger **Build Chart Agent Lab iOS App** with `upload_testflight: true`.
