# SafeWalk Android Java shell

This is the Java client integration point for the local FastAPI demonstrator. The web demo at `http://10.0.2.2:8000` is currently the complete interactive client; Android Studio is not available in this workspace, so this shell is not presented as a built APK.

Create an Android Studio **Empty Views Activity** project using Java, then place `SafeWalkActivity.java` in its app package. Add the INTERNET permission and `android:usesCleartextTraffic="true"` to the application manifest only for the local development demo. Set `BASE_URL` to your reachable FastAPI host before testing on a device.
