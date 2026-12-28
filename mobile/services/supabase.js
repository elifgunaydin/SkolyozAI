import 'react-native-url-polyfill/auto';
import AsyncStorage from '@react-native-async-storage/async-storage';
import { createClient } from '@supabase/supabase-js';
import { Platform } from 'react-native';

const supabaseUrl = process.env.EXPO_PUBLIC_SUPABASE_URL;
const supabaseAnonKey = process.env.EXPO_PUBLIC_SUPABASE_ANON_KEY;

if (!supabaseUrl || !supabaseAnonKey) {
  throw new Error('Supabase ayarları eksik. .env.example dosyasını .env olarak kopyalayıp doldurun.');
}

// Eğer ortam "web" ise AsyncStorage'ı devre dışı bırak, Supabase kendi web ayarını yapsın
const expoStorage = Platform.OS === 'web' ? undefined : AsyncStorage;

// Mobil uygulama için AsyncStorage ile yapılandırılmış Supabase istemcisi
export const supabase = createClient(supabaseUrl, supabaseAnonKey, {
  auth: {
    storage: expoStorage,
    autoRefreshToken: true,
    persistSession: true,
    detectSessionInUrl: false,
  },
});
