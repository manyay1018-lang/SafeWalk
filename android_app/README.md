# SafeWalk Android Java client

This directory contains a Java Gradle Android application scaffold that loads the existing responsive FastAPI client in a WebView. Authentication, nearby search, reports, routes, and SOS use the same backend APIs. Native location prompts use Android runtime permission checks.

## Build

Install Android Studio with Android SDK 35 and a compatible JDK/Gradle. From this directory run:

    gradle :app:assembleDebug

For the Android emulator, the debug build defaults to http://10.0.2.2:8000/; start the SafeWalk API on the host first. For a physical device, set the development server address:

    gradle :app:assembleDebug -PsafewalkBaseUrl=http://192.168.1.20:8000/

Debug builds allow cleartext HTTP for local development. Release builds do not; configure an HTTPS backend URL before release. Do not ship a debug build or a public server using HTTP.

The current workspace does not have Gradle, Java, or Android SDK installed, so this scaffold has not been built or tested on an emulator/device. It is not represented as a verified APK. Android permissions, WebView geolocation behavior, and backend reachability still require device verification.
