# Origin Access Control for secure S3 access
resource "aws_cloudfront_origin_access_control" "website" {
  name                              = "${var.domain_name}-oac"
  description                       = "OAC for ${var.domain_name}"
  origin_access_control_origin_type = "s3"
  signing_behavior                  = "always"
  signing_protocol                  = "sigv4"
}
# CloudFront Function to canonicalize /index.html, /docs/<topic>/, and trailing slashes
resource "aws_cloudfront_function" "rewrite_index" {
  name    = "${replace(var.domain_name, ".", "-")}-rewrite-index"
  runtime = "cloudfront-js-2.0"
  comment = "Canonicalize /index.html and /docs/<topic>/; rewrite / to index.html"
  publish = true
  code    = <<-EOT
   function redirect(loc) {
     return { statusCode: 301, statusDescription: 'Moved Permanently', headers: { location: { value: loc } } };
   }
   function handler(event) {
     var request = event.request;
     var uri = request.uri;
     var qs = request.querystring || {};
     if (uri === '/docs.html' && qs.doc && qs.doc.value) {
       return redirect('/docs/' + qs.doc.value + '/');
     }
     if (uri === '/docs.html') return redirect('/docs/');
     if (uri === '/docs' || uri === '/docs/' || uri.indexOf('/docs/') === 0) {
       if (!uri.endsWith('/') && uri.substring(uri.lastIndexOf('/') + 1).indexOf('.') === -1) {
         return redirect(uri + '/');
       }
       if (uri.endsWith('/')) {
         request.uri = '/docs.html';
         return request;
       }
     }
     if (uri === '/index.html') return redirect('/');
     if (uri.endsWith('/index.html')) return redirect(uri.slice(0, -'index.html'.length));
     if (uri.endsWith('/')) {
       request.uri += 'index.html';
       return request;
     }
     var lastSlash = uri.lastIndexOf('/');
     if (uri.substring(lastSlash + 1).indexOf('.') === -1) {
       return redirect(uri + '/');
     }
     return request;
   }
 EOT
}
# Sandboxed frames (code editor, diagrams) have an opaque origin ("null"), so
# their module scripts, styles and fonts are CORS requests with `Origin: null`.
# A response headers policy only answers CORS when it matches the request's
# Origin; this function adds the header to every response unconditionally,
# cache hits included. Everything here is public and served without
# credentials, so `*` is safe and grants the frames nothing beyond reading
# public files.
resource "aws_cloudfront_function" "cors" {
  name    = "${replace(var.domain_name, ".", "-")}-cors"
  runtime = "cloudfront-js-2.0"
  comment = "Allow opaque-origin sandbox frames to load public assets"
  publish = true
  code    = <<-EOT
    function handler(event) {
      var response = event.response;
      response.headers['access-control-allow-origin'] = { value: '*' };
      return response;
    }
  EOT
}


resource "aws_cloudfront_distribution" "website" {
  enabled             = true
  is_ipv6_enabled     = true
  default_root_object = "index.html"
  aliases             = [var.domain_name]
  comment             = "Distribution for ${var.domain_name}"
  price_class         = "PriceClass_100"

  origin {
    domain_name              = aws_s3_bucket.website.bucket_regional_domain_name
    origin_id                = "s3-${aws_s3_bucket.website.id}"
    origin_access_control_id = aws_cloudfront_origin_access_control.website.id
  }

  default_cache_behavior {
    allowed_methods            = ["GET", "HEAD", "OPTIONS"]
    cached_methods             = ["GET", "HEAD"]
    target_origin_id           = "s3-${aws_s3_bucket.website.id}"
    viewer_protocol_policy     = "redirect-to-https"
    compress                   = true
    cache_policy_id            = "658327ea-f89d-4fab-a63d-7e88639e58f6" # Managed-CachingOptimized (Brotli + Gzip)
    response_headers_policy_id = aws_cloudfront_response_headers_policy.security_headers.id

    function_association {
      event_type   = "viewer-request"
      function_arn = aws_cloudfront_function.rewrite_index.arn
    }
    function_association {
      event_type   = "viewer-response"
      function_arn = aws_cloudfront_function.cors.arn
    }
  }

  custom_error_response {
    error_code            = 404
    response_code         = 404
    response_page_path    = "/error.html"
    error_caching_min_ttl = 300
  }
  custom_error_response {
    error_code            = 403
    response_code         = 404
    response_page_path    = "/error.html"
    error_caching_min_ttl = 300
  }


  restrictions {
    geo_restriction {
      restriction_type = "none"
    }
  }

  viewer_certificate {
    acm_certificate_arn      = aws_acm_certificate_validation.website.certificate_arn
    ssl_support_method       = "sni-only"
    minimum_protocol_version = "TLSv1.2_2021"
  }
}
