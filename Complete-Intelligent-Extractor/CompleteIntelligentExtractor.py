"""
COMPLETE INTELLIGENT EXTRACTOR - Best of Both Worlds
Combines:
- Perfect email extraction from original code
- Perfect H1/company name extraction from original code
- Perfect domain separation (unique vs common) from new code
- Phone extraction
- Contact form detection
- Social media detection
"""

import re
import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
import asyncio
import aiohttp
from bs4 import BeautifulSoup
from datetime import datetime
import warnings
from typing import List, Dict, Set
import time
from collections import Counter
from urllib.parse import urlparse
warnings.filterwarnings('ignore')


class CompleteIntelligentExtractor:
    def __init__(self, max_concurrent=100, timeout=50, verbose=True):
        self.max_concurrent = max_concurrent
        self.timeout = timeout
        self.verbose = verbose
        self.company_model = None

        # Domain tracking
        self.all_domains_found = Counter()
        self.domain_sources = {}

        # Known exact common domains — used with EXACT match only, never substring
        self.known_common_patterns = {
            # Social Media
            'facebook.com', 'fb.com', 'twitter.com', 'x.com', 'linkedin.com',
            'instagram.com', 'youtube.com', 'tiktok.com', 'pinterest.com',
            'whatsapp.com', 'telegram.org', 'snapchat.com', 'reddit.com',

            # Tech/Platform
            'google.com', 'microsoft.com', 'apple.com', 'adobe.com',
            'cloudflare.com', 'amazonaws.com', 'googleusercontent.com',

            # CDN/Hosting
            'cdn.com', 'cloudfront.net', 'akamai.net', 'fastly.net',
        }

        # Exact social media domains for classify_domains — NO substring matching
        self.social_exact = {
            'facebook.com', 'fb.com', 'twitter.com', 'x.com', 'linkedin.com',
            'instagram.com', 'youtube.com', 'tiktok.com', 'pinterest.com',
            'snapchat.com', 'reddit.com', 'whatsapp.com', 'telegram.org',
        }

        self.stats = {
            'total_urls': 0,
            'successful': 0,
            'failed': 0,
            'urls_with_emails': 0,
            'urls_with_unique_domains': 0,
            'total_emails': 0,
            'total_unique_domains': 0,
        }

    def log(self, message):
        if self.verbose:
            print(message)

    def train_company_model(self):
        """Train model for company name detection"""
        self.log("🚀 Training company name detection model...")

        company_names = [
            'ZELL System Inc', 'ZeroError', 'Ziglift Material Handling', 'Zima Dynamic LLC',
            'Google', 'Microsoft', 'Apple', 'Amazon', 'Tesla', 'Meta',
            'Epic Systems', 'Material Handling Solutions', 'Warehouse Systems',
            'Zonex Systems', 'Zone First', 'A-Tek LLC', 'Accu-Assembly Inc.',
        ]

        non_company = [
            'Home', 'Welcome', 'Exhibitor', 'Details', 'MODEX 2026', 'Conference',
            'Company Information', 'Contact Us', 'About', 'Products', 'Services',
        ]

        data = [{'text': c, 'label': 1} for c in company_names] + \
               [{'text': c, 'label': 0} for c in non_company]

        df = pd.DataFrame(data)
        X = pd.DataFrame([self.extract_company_features(t) for t in df['text']])
        y = df['label']

        self.company_model = GradientBoostingClassifier(n_estimators=100, max_depth=4, random_state=42)
        self.company_model.fit(X, y)
        self.log("✅ Model trained!\n")

    def extract_company_features(self, text):
        """Extract features for company name classification"""
        return {
            'length': len(text),
            'num_words': len(text.split()),
            'num_capitals': sum(1 for c in text if c.isupper()),
            'starts_with_capital': 1 if text and text[0].isupper() else 0,
        }

    def clean_company_name(self, name):
        """Clean company name from H1 or title"""
        if not name or len(name) < 2:
            return None

        # Remove common suffixes
        suffixes_to_remove = [
            '- exhibitor', '| exhibitor', '- modex', '| modex', '- details',
            '- company information', '| company information', '- profile', '| profile'
        ]

        name_lower = name.lower()
        for suffix in suffixes_to_remove:
            if suffix in name_lower:
                parts = re.split(re.escape(suffix.split('-')[0] if '-' in suffix else suffix.split('|')[0]),
                               name, flags=re.IGNORECASE)
                name = parts[0]
                break

        name = ' '.join(name.split()).strip(' -|:')

        # Skip generic words that aren't company names
        generic_words = {'home', 'welcome', 'exhibitor', 'details', 'profile',
                        'company information', 'contact us', 'about', 'products', 'services'}
        if name.lower() in generic_words:
            return None

        return name if len(name) >= 2 else None

    # ============================================================================
    # EMAIL EXTRACTION (from original perfect code)
    # ============================================================================

    def extract_emails_from_page(self, html, text, soup):
        """Extract ALL emails using multiple methods - ORIGINAL WORKING CODE"""
        email_pattern = r'\b[a-zA-Z0-9][a-zA-Z0-9._%+-]*@[a-zA-Z0-9][a-zA-Z0-9.-]*\.[a-zA-Z]{2,}\b'

        # Search in text
        emails_from_text = re.findall(email_pattern, text)

        # Search in raw HTML (sometimes emails are in mailto: links or data attributes)
        emails_from_html = re.findall(email_pattern, html)

        # Search in mailto links
        mailto_links = soup.find_all('a', href=re.compile(r'mailto:', re.I))
        emails_from_mailto = [link['href'].replace('mailto:', '').split('?')[0] for link in mailto_links]

        # Combine all emails
        all_emails = set(emails_from_text + emails_from_html + emails_from_mailto)

        # Filter out obviously bad ones
        valid_emails = []
        for email in all_emails:
            email_lower = email.lower()
            # Skip file extensions
            if any(ext in email_lower for ext in ['.png', '.jpg', '.jpeg', '.gif', '.svg', '.css', '.js', '.pdf', '.mp4']):
                continue
            # Skip obviously fake
            if email_lower.startswith('test@') or '@test' in email_lower:
                continue
            valid_emails.append(email)

        return valid_emails

    # ============================================================================
    # DOMAIN EXTRACTION (from new perfect code)
    # ============================================================================

    def extract_domain_from_url(self, url):
        """Extract clean domain from URL"""
        try:
            # Handle mailto: links
            if url.startswith('mailto:'):
                email = url.replace('mailto:', '').split('?')[0]
                if '@' in email:
                    return email.split('@')[1].lower()
                return None

            # Parse URL
            if not url.startswith('http'):
                url = 'http://' + url

            parsed = urlparse(url)
            domain = parsed.netloc.lower()

            # Remove www.
            if domain.startswith('www.'):
                domain = domain[4:]

            # Remove port
            if ':' in domain:
                domain = domain.split(':')[0]

            return domain if domain else None
        except:
            return None

    def is_valid_domain(self, domain):
        """Check if domain is valid and not a file/resource"""
        if not domain or len(domain) < 4:
            return False

        if '.' not in domain:
            return False

        # Skip file extensions
        invalid_extensions = [
            '.png', '.jpg', '.jpeg', '.gif', '.svg', '.webp', '.ico',
            '.css', '.js', '.json', '.xml', '.pdf', '.doc', '.docx',
            '.zip', '.mp4', '.mp3', '.avi', '.mov', '.woff', '.ttf'
        ]
        for ext in invalid_extensions:
            if domain.endswith(ext):
                return False

        # Skip localhost and IPs
        if 'localhost' in domain or domain.replace('.', '').replace(':', '').isdigit():
            return False

        # Domain should end with valid TLD
        parts = domain.split('.')
        if len(parts) < 2:
            return False

        tld = parts[-1]
        if len(tld) < 2 or not tld.isalpha():
            return False

        return True

    def is_exact_common_domain(self, domain, exact_set):
        """
        FIXED: Check domain against a set using EXACT match only.
        Prevents short patterns like 'x.com' from wrongly matching
        domains like 'vertix.com', 'matrix.com', 'helix.com', etc.

        Rules:
          - domain == pattern          → exact match      (x.com == x.com ✅)
          - domain ends with .pattern  → subdomain match  (m.facebook.com ✅)
          - 'x.com' in 'vertix.com'    → BLOCKED          (vertix.com ✅ stays unique)
        """
        domain = domain.lower()
        for pattern in exact_set:
            if domain == pattern:
                return True
            if domain.endswith('.' + pattern):
                return True
        return False

    def extract_all_domains_from_page(self, html, text, soup):
        """Extract ALL possible domains from the page using 7 methods"""
        domains_found = set()

        # Method 1: Extract from ALL href attributes
        for tag in soup.find_all(['a', 'link', 'area']):
            href = tag.get('href', '')
            domain = self.extract_domain_from_url(href)
            if domain and self.is_valid_domain(domain):
                domains_found.add(domain)
                self.domain_sources.setdefault(domain, set()).add('href')

        # Method 2: Extract from src attributes
        for tag in soup.find_all(['img', 'script', 'iframe', 'video', 'audio', 'source']):
            src = tag.get('src', '')
            domain = self.extract_domain_from_url(src)
            if domain and self.is_valid_domain(domain):
                domains_found.add(domain)
                self.domain_sources.setdefault(domain, set()).add('src')

        # Method 3: Extract from data attributes
        for tag in soup.find_all(True):
            for attr, value in tag.attrs.items():
                if isinstance(value, str) and ('url' in attr.lower() or 'link' in attr.lower()):
                    domain = self.extract_domain_from_url(value)
                    if domain and self.is_valid_domain(domain):
                        domains_found.add(domain)
                        self.domain_sources.setdefault(domain, set()).add('data-attr')

        # Method 4: Pattern matching in visible text
        domain_patterns = [
            r'(?:https?://)?(?:www\.)?([a-zA-Z0-9-]+(?:\.[a-zA-Z0-9-]+)*\.[a-zA-Z]{2,})',
            r'\b(?:www\.)([a-zA-Z0-9-]+(?:\.[a-zA-Z0-9-]+)*\.[a-zA-Z]{2,})\b',
        ]

        for pattern in domain_patterns:
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                domain = match.group(1) if match.lastindex else match.group(0)
                domain = self.extract_domain_from_url(domain)
                if domain and self.is_valid_domain(domain):
                    domains_found.add(domain)
                    self.domain_sources.setdefault(domain, set()).add('text-pattern')

        # Method 5: Extract from raw HTML
        html_pattern = r'(?:https?://|www\.)([a-zA-Z0-9-]+(?:\.[a-zA-Z0-9-]+)*\.[a-zA-Z]{2,})'
        matches = re.finditer(html_pattern, html, re.IGNORECASE)
        for match in matches:
            domain = match.group(1) if match.lastindex else match.group(0)
            domain = self.extract_domain_from_url(domain)
            if domain and self.is_valid_domain(domain):
                domains_found.add(domain)
                self.domain_sources.setdefault(domain, set()).add('html-raw')

        # Method 6: Extract from meta tags
        meta_tags = soup.find_all('meta')
        for meta in meta_tags:
            content = meta.get('content', '')
            if content:
                domain = self.extract_domain_from_url(content)
                if domain and self.is_valid_domain(domain):
                    domains_found.add(domain)
                    self.domain_sources.setdefault(domain, set()).add('meta')

        # Method 7: Extract from email addresses
        email_pattern = r'\b[a-zA-Z0-9._%+-]+@([a-zA-Z0-9.-]+\.[a-zA-Z]{2,})\b'
        email_matches = re.finditer(email_pattern, text)
        for match in email_matches:
            domain = match.group(1).lower()
            if self.is_valid_domain(domain):
                domains_found.add(domain)
                self.domain_sources.setdefault(domain, set()).add('email')

        return list(domains_found)

    def classify_domains(self, all_results, frequency_threshold=0.25):
        """Classify domains as common or unique using ML-based approach"""
        total_pages = len([r for r in all_results if r['status'] == 'success'])
        if total_pages == 0:
            return set(), {}

        common_domains = set()
        domain_info = {}

        for domain, count in self.all_domains_found.items():
            frequency = count / total_pages

            is_common = False
            reasons = []

            # FIXED: all checks use is_exact_common_domain() — exact match only
            # This prevents 'x.com' from catching 'vertix.com', etc.
            if self.is_exact_common_domain(domain, self.known_common_patterns):
                is_common = True
                reasons.append('known_pattern')

            # High frequency across pages
            if frequency >= frequency_threshold:
                is_common = True
                reasons.append(f'high_frequency_{frequency:.1%}')

            # FIXED: exact social media match only
            if self.is_exact_common_domain(domain, self.social_exact):
                is_common = True
                reasons.append('social_media')

            # FIXED: exact event platform match only
            if self.is_exact_common_domain(domain, self.event_exact):
                is_common = True
                reasons.append('event_platform')

            domain_info[domain] = {
                'count': count,
                'frequency': frequency,
                'is_common': is_common,
                'reasons': reasons,
                'sources': list(self.domain_sources.get(domain, set()))
            }

            if is_common:
                common_domains.add(domain)

        return common_domains, domain_info

    # ============================================================================
    # MAIN PROCESSING
    # ============================================================================

    async def fetch_url_async(self, session, url, semaphore):
        """Fetch URL content"""
        async with semaphore:
            try:
                async with session.get(url, timeout=aiohttp.ClientTimeout(total=self.timeout)) as response:
                    if response.status != 200:
                        return {'url': url, 'error': f'HTTP {response.status}', 'success': False}

                    html = await response.text()
                    soup = BeautifulSoup(html, 'html.parser')

                    # Get clean text
                    soup_text = BeautifulSoup(html, 'html.parser')
                    for element in soup_text(['script', 'style', 'noscript']):
                        element.decompose()
                    text = soup_text.get_text(separator=' ', strip=True)

                    title = soup.find('title').get_text() if soup.find('title') else ''

                    return {
                        'url': url,
                        'html': html,
                        'text': text,
                        'title': title,
                        'soup': soup,
                        'success': True,
                        'error': None
                    }

            except asyncio.TimeoutError:
                return {'url': url, 'error': 'Timeout', 'success': False}
            except Exception as e:
                return {'url': url, 'error': str(e)[:100], 'success': False}

    async def process_url(self, url_data):
        """Extract EVERYTHING from the page"""
        if not url_data['success']:
            return {
                'url': url_data['url'],
                'page_title': '',
                'h1_tags': [],
                'companies': [],
                'emails': [],
                'all_domains': [],
                'phones': [],
                'has_contact_form': False,
                'has_social_media': False,
                'status': 'failed'
            }

        text = url_data['text']
        html = url_data['html']
        soup = url_data['soup']
        page_title = url_data['title']

        # === EMAILS (original working code) ===
        emails = self.extract_emails_from_page(html, text, soup)

        # === DOMAINS (new perfect code) ===
        all_domains = self.extract_all_domains_from_page(html, text, soup)

        # Update global domain counter
        for domain in all_domains:
            self.all_domains_found[domain] += 1

        # === H1 TAGS and COMPANY NAMES (original working code) ===
        h1_tags = []
        companies = []

        # Get all H1 tags
        h1_elements = soup.find_all('h1')
        for h1 in h1_elements[:5]:  # Get up to 5 H1 tags
            h1_text = h1.get_text(strip=True)
            if h1_text and len(h1_text) >= 2:
                h1_tags.append(h1_text)

        # Extract company name from title
        title_text = self.clean_company_name(page_title)
        if title_text:
            companies.append(title_text)

        # Extract company names from H1 tags
        for h1_text in h1_tags:
            cleaned = self.clean_company_name(h1_text)
            if cleaned and cleaned not in companies:
                companies.append(cleaned)

        # === PHONES (original working code) ===
        phone_pattern = r'\b(?:\+?1[-.]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b'
        phones = list(set(re.findall(phone_pattern, text)))

        # === ADDITIONAL INFO (original working code) ===
        has_contact_form = bool(soup.find('form')) or 'contact form' in text.lower()
        social_patterns = ['facebook.com', 'twitter.com', 'linkedin.com', 'instagram.com']
        has_social_media = any(pattern in html.lower() for pattern in social_patterns)

        return {
            'url': url_data['url'],
            'page_title': page_title,
            'h1_tags': h1_tags,
            'companies': companies,
            'emails': emails,
            'all_domains': all_domains,
            'phones': phones,
            'has_contact_form': has_contact_form,
            'has_social_media': has_social_media,
            'status': 'success'
        }

    async def extract_from_urls_batch(self, urls: List[str]) -> List[Dict]:
        """Process URLs and extract everything"""
        start_time = time.time()
        self.stats['total_urls'] = len(urls)

        self.log(f"\n{'='*80}")
        self.log(f"🚀 COMPLETE INTELLIGENT EXTRACTOR - Best of Both Worlds")
        self.log(f"{'='*80}")
        self.log(f"URLs to process: {len(urls)}")
        self.log(f"{'='*80}\n")

        semaphore = asyncio.Semaphore(self.max_concurrent)
        connector = aiohttp.TCPConnector(limit=self.max_concurrent, limit_per_host=10)

        async with aiohttp.ClientSession(
            connector=connector,
            headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'},
        ) as session:

            self.log("📡 Step 1/3: Fetching all URLs...")
            fetch_tasks = [self.fetch_url_async(session, url, semaphore) for url in urls]
            url_data_list = await asyncio.gather(*fetch_tasks)

            successful = sum(1 for d in url_data_list if d.get('success', False))
            self.log(f"   ✅ Successfully fetched: {successful}/{len(urls)}\n")

            self.log("🔍 Step 2/3: Extracting emails, H1 tags, domains, phones...")
            process_tasks = [self.process_url(url_data) for url_data in url_data_list]
            results = await asyncio.gather(*process_tasks)

            total_emails = sum(len(r['emails']) for r in results)
            total_domains = sum(len(r['all_domains']) for r in results)
            self.log(f"   ✅ Emails found: {total_emails}")
            self.log(f"   ✅ Domains found: {total_domains}\n")

        # Classify domains
        self.log("🧠 Step 3/3: Classifying domains (common vs unique)...")
        common_domains, domain_info = self.classify_domains(results, frequency_threshold=0.25)

        self.log(f"\n{'='*80}")
        self.log(f"📊 DOMAIN CLASSIFICATION")
        self.log(f"{'='*80}")
        self.log(f"Common domains identified: {len(common_domains)}")
        if common_domains:
            self.log(f"\n🔗 Common Domains:")
            for domain in sorted(common_domains):
                info = domain_info[domain]
                self.log(f"   • {domain:35} | {info['count']:3} pages ({info['frequency']:6.1%})")

        # Update results with classification
        for result in results:
            if result['status'] == 'success':
                unique = []
                common = []

                for domain in result['all_domains']:
                    if domain in common_domains:
                        common.append(domain)
                    else:
                        unique.append(domain)

                result['unique_domains'] = unique
                result['common_domains'] = common

        # Calculate final stats
        self.stats['successful'] = successful
        self.stats['urls_with_emails'] = sum(1 for r in results if r.get('emails', []))
        self.stats['urls_with_unique_domains'] = sum(1 for r in results if r.get('unique_domains', []))
        self.stats['total_emails'] = sum(len(r.get('emails', [])) for r in results)
        self.stats['total_unique_domains'] = sum(len(r.get('unique_domains', [])) for r in results)
        self.stats['total_time'] = time.time() - start_time

        self.log(f"\n{'='*80}")
        self.log(f"✅ EXTRACTION COMPLETE")
        self.log(f"{'='*80}")
        self.log(f"Pages with emails: {self.stats['urls_with_emails']}/{len(urls)}")
        self.log(f"Pages with unique domains: {self.stats['urls_with_unique_domains']}/{len(urls)}")
        self.log(f"Total emails: {self.stats['total_emails']}")
        self.log(f"Total unique domains: {self.stats['total_unique_domains']}")
        self.log(f"Processing time: {self.stats['total_time']:.2f}s")
        self.log(f"{'='*80}\n")

        return results

    def export_to_excel(self, results, filename='complete_extraction.xlsx'):
        """Export with ALL columns"""
        rows = []
        for result in results:
            rows.append({
                'url': result['url'],
                'page_title': result.get('page_title', ''),
                'h1_tags': ' | '.join(result.get('h1_tags', [])),
                'company': ', '.join(result.get('companies', [])),
                'emails': ', '.join(result.get('emails', [])),
                'unique_domains': ', '.join(result.get('unique_domains', [])),
                'common_domains': ', '.join(result.get('common_domains', [])),
                'phones': ', '.join(result.get('phones', [])),
                'has_contact_form': 'Yes' if result.get('has_contact_form', False) else 'No',
                'has_social_media': 'Yes' if result.get('has_social_media', False) else 'No',
                'status': result['status']
            })

        df = pd.DataFrame(rows)

        try:
            df.to_excel(filename, index=False, engine='openpyxl')
            self.log(f"\n📊 Exported to {filename}")
        except:
            csv_file = filename.replace('.xlsx', '.csv')
            df.to_csv(csv_file, index=False)
            self.log(f"\n📊 Exported to {csv_file}")

        return df


async def main():
    extractor = CompleteIntelligentExtractor(max_concurrent=100, timeout=30)
    extractor.train_company_model()

    # Your URLs here - just paste them between the triple quotes
    urls_text = """


https://example.com/
https://example.com/2
https://example.com/3
https://example.com/4
https://example.com/5
https://example.com/6


"""

    # Convert to list and clean up
    urls = [url.strip() for url in urls_text.strip().split('\n') if url.strip()]

    results = await extractor.extract_from_urls_batch(urls)

    # Show detailed results
    print(f"\n📋 DETAILED RESULTS:")
    print(f"{'='*80}\n")

    for i, result in enumerate(results, 1):
        if result['status'] == 'success':
            print(f"{i}. {result['page_title'][:70]}")
            print(f"   🏢 Company: {', '.join(result['companies']) if result['companies'] else 'None'}")
            print(f"   📄 H1 Tags: {' | '.join(result['h1_tags'][:3]) if result['h1_tags'] else 'None'}")
            print(f"   📧 Emails: {', '.join(result['emails']) if result['emails'] else '❌ No emails'}")
            print(f"   🌐 Unique Domains: {', '.join(result['unique_domains']) if result['unique_domains'] else '❌ None'}")
            print(f"   🔗 Common Domains: {', '.join(result['common_domains'][:3]) if result['common_domains'] else 'None'}")
            if len(result['common_domains']) > 3:
                print(f"       ... and {len(result['common_domains']) - 3} more")
            print(f"   📞 Phones: {', '.join(result['phones']) if result['phones'] else 'None'}")
            print()

    # Export to Excel
    df = extractor.export_to_excel(results, 'complete_extraction.xlsx')

    print("\n✅ COMPLETE! Check your Excel file with ALL columns:")
    print("   📄 h1_tags - All H1 headings from the page")
    print("   🏢 company - Extracted company names")
    print("   📧 emails - All email addresses found")
    print("   🌐 unique_domains - Company websites")
    print("   🔗 common_domains - Social media, platforms, etc.")
    print("   📞 phones - Phone numbers")

    if extractor.stats['total_emails'] == 0:
        print("\n⚠️  WARNING: No emails found!")
        print("   • Emails may be hidden behind login")
        print("   • Check the unique_domains column for company websites")


if __name__ == "__main__":
    try:
        import nest_asyncio
        nest_asyncio.apply()
    except:
        pass

    asyncio.run(main())