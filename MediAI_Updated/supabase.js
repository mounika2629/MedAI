const SUPABASE_URL = "https://djcluwnkcmurlvgqwtoj.supabase.co";

const SUPABASE_PUBLISHABLE_KEY =
    "sb_publishable_1cecSxglfdKU3PDdU1tNtw_7Pfb6MaS";

window.supabaseReady = import(
    "https://esm.sh/@supabase/supabase-js@2"
).then(({ createClient }) => {

    window.sb = createClient(
        SUPABASE_URL,
        SUPABASE_PUBLISHABLE_KEY
    );

    console.log("Supabase connected successfully!");

}).catch((error) => {
    console.error("Supabase connection error:", error);
});