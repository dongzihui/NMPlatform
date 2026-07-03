function submitForm() {
    const form = document.getElementById('myForm');
    const formData = new FormData(form);

    fetch('http://127.0.0.1:5000/', {
        method: 'POST',
        body: formData,
        headers: {
            'Content-Type': 'application/x-www-form-urlencoded' // 注意：FormData会自动设置正确的Content-Type，这里只是为了说明
        } // 但实际上FormData的Content-Type是multipart/form-data，所以这里的header可以省略
    })
    .then(response => response.json())
    .then(data => {
        console.log('Success:', data);
        alert('Form submitted successfully!');
        displayData(data)
    })
    .catch((error) => {
        console.error('Error:', error);
        alert('Failed to submit form.');
    });
}
//document.getElementById('content281').addEventListener('click', function() {
//
//    document.getElementById('responseData').innerText = 'Hello, World!';
//
//
//});