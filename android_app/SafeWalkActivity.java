package org.safewalk.ai;

import android.app.Activity;
import android.os.Bundle;
import android.webkit.WebView;
import android.webkit.WebViewClient;

/** Java WebView shell for the responsive SafeWalk local-first client. */
public final class SafeWalkActivity extends Activity {
    private static final String BASE_URL = "http://10.0.2.2:8000/";
    @Override public void onCreate(Bundle state) {
        super.onCreate(state);
        WebView view = new WebView(this);
        view.getSettings().setJavaScriptEnabled(true);
        view.setWebViewClient(new WebViewClient());
        setContentView(view);
        view.loadUrl(BASE_URL);
    }
}
